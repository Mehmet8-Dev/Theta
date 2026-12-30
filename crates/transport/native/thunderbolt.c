// Thin Apple Verbs adapter. No network protocol decisions cross this ABI.
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct theta_tb_api {
    __typeof__(&ibv_get_device_list) get_device_list;
    __typeof__(&ibv_free_device_list) free_device_list;
    __typeof__(&ibv_get_device_name) get_device_name;
    __typeof__(&ibv_open_device) open_device;
    __typeof__(&ibv_close_device) close_device;
    __typeof__(&ibv_query_device) query_device;
    __typeof__(&ibv_query_port) query_port;
    __typeof__(&ibv_query_gid) query_gid;
    __typeof__(&ibv_alloc_pd) alloc_pd;
    __typeof__(&ibv_dealloc_pd) dealloc_pd;
    __typeof__(&ibv_reg_mr) reg_mr;
    __typeof__(&ibv_dereg_mr) dereg_mr;
    __typeof__(&ibv_create_cq) create_cq;
    __typeof__(&ibv_destroy_cq) destroy_cq;
    __typeof__(&ibv_create_qp) create_qp;
    __typeof__(&ibv_modify_qp) modify_qp;
    __typeof__(&ibv_destroy_qp) destroy_qp;
};

struct theta_tb {
    void *driver;
    struct theta_tb_api api;
    struct ibv_context *context;
    struct ibv_pd *pd;
    struct ibv_mr *mr;
    struct ibv_mr *shared[32];
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    unsigned char *buffer;
    size_t size;
    size_t stride;
    uint64_t max_mr_size;
    uint32_t psn;
    int gid_index;
    enum ibv_mtu mtu;
    bool tx_live;
    bool rx_live;
};

int theta_tb_quiesce(struct theta_tb *peer) {
    if (peer->qp && peer->api.destroy_qp(peer->qp) != 0) return EIO;
    peer->qp = NULL;
    return 0;
}

int theta_tb_close(struct theta_tb *peer) {
    if (!peer) return 0;
    // Do not release registered storage if the driver cannot stop DMA.
    if (theta_tb_quiesce(peer)) return EIO;
    for (unsigned i = 0; i < 32; ++i) {
        if (peer->shared[i] && peer->api.dereg_mr(peer->shared[i]) != 0) return EIO;
    }
    if (peer->mr && peer->api.dereg_mr(peer->mr) != 0) return EIO;
    if (peer->cq) peer->api.destroy_cq(peer->cq);
    if (peer->pd) peer->api.dealloc_pd(peer->pd);
    if (peer->context) peer->api.close_device(peer->context);
    if (peer->driver) dlclose(peer->driver);
    free(peer->buffer);
    free(peer);
    return 0;
}

static void put32(unsigned char *out, uint32_t value) {
    value = htonl(value);
    memcpy(out, &value, sizeof(value));
}
static uint32_t get32(const unsigned char *in) {
    uint32_t value;
    memcpy(&value, in, sizeof(value));
    return ntohl(value);
}

struct theta_tb *theta_tb_open(const char *name, size_t size, unsigned char info[32], int *status) {
    *status = EINVAL;
    if (size == 0 || size > 16773120) return NULL;
    *status = ENOTSUP;
    if (__builtin_available(macOS 26.2, *)) {
        // Older releases can run the TCP stage without loading Verbs.
    } else {
        return NULL;
    }
    struct theta_tb *peer = calloc(1, sizeof(*peer));
    if (!peer) return NULL;
    peer->driver = dlopen("/usr/lib/librdma.dylib", RTLD_LOCAL | RTLD_NOW);
    if (!peer->driver) goto failed;
#define LOAD(name) do { \
    peer->api.name = (__typeof__(peer->api.name))dlsym(peer->driver, "ibv_" #name); \
    if (!peer->api.name) goto failed; \
} while (0)
    LOAD(get_device_list); LOAD(free_device_list); LOAD(get_device_name);
    LOAD(open_device); LOAD(close_device); LOAD(query_device); LOAD(query_port); LOAD(query_gid);
    LOAD(alloc_pd); LOAD(dealloc_pd); LOAD(reg_mr); LOAD(dereg_mr);
    LOAD(create_cq); LOAD(destroy_cq); LOAD(create_qp); LOAD(modify_qp); LOAD(destroy_qp);
#undef LOAD
    *status = ENODEV;
    struct ibv_device **list = peer->api.get_device_list(NULL);
    if (!list) goto failed;
    for (int i = 0; list[i]; ++i) {
        if (strcmp(peer->api.get_device_name(list[i]), name) == 0) {
            peer->context = peer->api.open_device(list[i]);
            break;
        }
    }
    peer->api.free_device_list(list);
    if (!peer->context) goto failed;
    struct ibv_port_attr port = {0};
    struct verbs_context *verbs = verbs_get_ctx_op(peer->context, query_port);
    int port_status = verbs
        ? verbs->query_port(peer->context, 1, &port, sizeof(port))
        : peer->api.query_port(peer->context, 1, (struct _compat_ibv_port_attr *)&port);
    *status = ENETDOWN;
    if (port_status || port.state != IBV_PORT_ACTIVE)
        goto failed;
    struct ibv_device_attr device = {0};
    *status = ENOTSUP;
    if (peer->api.query_device(peer->context, &device) || device.phys_port_cnt != 1 ||
        device.max_qp < 1 || device.max_qp_wr < 1 || device.max_sge < 1 ||
        device.max_cq < 1 || device.max_cqe < 4 || device.max_mr < 1 ||
        port.active_mtu < IBV_MTU_256 || port.active_mtu > IBV_MTU_4096)
        goto failed;
    peer->max_mr_size = device.max_mr_size;
    *status = EMSGSIZE;
    if (size > port.max_msg_sz) goto failed;
    union ibv_gid gid = {0};
    const unsigned char ipv4_mapped[12] = {0,0,0,0,0,0,0,0,0,0,0xff,0xff};
    peer->gid_index = -1;
    *status = EADDRNOTAVAIL;
    for (int i = 0; i < port.gid_tbl_len && i <= UINT8_MAX; ++i) {
        if (!peer->api.query_gid(peer->context, 1, i, &gid) &&
            memcmp(gid.raw, ipv4_mapped, 12) == 0 &&
            get32(gid.raw + 12) != 0) {
            peer->gid_index = i;
            break;
        }
    }
    if (peer->gid_index < 0) goto failed;
    const size_t page = (size_t)getpagesize();
    peer->size = size;
    peer->stride = ((size + page - 1) / page) * page;
    *status = ENOMEM;
    if (2 * peer->stride > peer->max_mr_size) goto failed;
    if (posix_memalign((void **)&peer->buffer, page, 2 * peer->stride)) goto failed;
    peer->pd = peer->api.alloc_pd(peer->context);
    if (!peer->pd) goto failed;
    peer->mr = peer->api.reg_mr(peer->pd, peer->buffer, 2 * peer->stride, IBV_ACCESS_LOCAL_WRITE);
    if (!peer->mr) goto failed;
    peer->cq = peer->api.create_cq(peer->context, 4, NULL, NULL, 0);
    if (!peer->cq) goto failed;
    struct ibv_qp_init_attr init = {
        .send_cq = peer->cq, .recv_cq = peer->cq,
        .cap = {.max_send_wr=1, .max_recv_wr=1, .max_send_sge=1, .max_recv_sge=1},
        .qp_type = IBV_QPT_UC,
    };
    peer->qp = peer->api.create_qp(peer->pd, &init);
    if (!peer->qp) goto failed;
    *status = EIO;
    if (init.cap.max_send_wr < 1 || init.cap.max_recv_wr < 1 ||
        init.cap.max_send_sge < 1 || init.cap.max_recv_sge < 1)
        goto failed;
    struct ibv_qp_attr attr = {.qp_state=IBV_QPS_INIT, .port_num=1};
    if (peer->api.modify_qp(peer->qp, &attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
        goto failed;
    peer->psn = arc4random() & 0xffffff;
    peer->mtu = port.active_mtu;
    memcpy(info, gid.raw, 16);
    put32(info+16, peer->qp->qp_num);
    put32(info+20, peer->psn);
    put32(info+24, port.lid);
    put32(info+28, (uint32_t)peer->mtu);
    *status = 0;
    return peer;
failed:
    theta_tb_close(peer);
    return NULL;
}

int theta_tb_connect(struct theta_tb *peer, const unsigned char info[32]) {
    uint32_t qp = get32(info+16), psn = get32(info+20), lid = get32(info+24), mtu = get32(info+28);
    if (!peer->qp || !qp || qp > 0xffffff || psn > 0xffffff || lid > UINT16_MAX ||
        mtu < IBV_MTU_256 || mtu > IBV_MTU_4096) return EINVAL;
    struct ibv_qp_attr rtr = {
        .qp_state=IBV_QPS_RTR, .path_mtu=mtu < peer->mtu ? mtu : peer->mtu,
        .rq_psn=psn, .dest_qp_num=qp,
        .ah_attr={.dlid=lid, .port_num=1, .is_global=1,
                  .grh={.hop_limit=1, .sgid_index=peer->gid_index}},
    };
    memcpy(rtr.ah_attr.grh.dgid.raw, info, 16);
    int result = peer->api.modify_qp(peer->qp, &rtr, IBV_QP_STATE | IBV_QP_AV |
                                     IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN);
    if (result) return result;
    struct ibv_qp_attr rts = {.qp_state=IBV_QPS_RTS, .sq_psn=peer->psn};
    return peer->api.modify_qp(peer->qp, &rts, IBV_QP_STATE | IBV_QP_SQ_PSN);
}

int theta_tb_post_recv(struct theta_tb *peer, size_t len) {
    if (!peer->qp || peer->rx_live || !len || len > peer->size) return EINVAL;
    struct ibv_sge segment = {.addr=(uintptr_t)peer->buffer, .length=len, .lkey=peer->mr->lkey};
    struct ibv_recv_wr item = {.wr_id=1, .sg_list=&segment, .num_sge=1}, *bad = NULL;
    int rc = ibv_post_recv(peer->qp, &item, &bad);
    if (!rc) peer->rx_live = true;
    return rc;
}

int theta_tb_post_send(struct theta_tb *peer, const void *header, size_t head,
                       const void *body, size_t len) {
    if (!peer->qp || peer->tx_live || head > peer->size || !len || len > peer->size-head) return EINVAL;
    unsigned char *tx = peer->buffer + peer->stride;
    memcpy(tx, header, head);
    memcpy(tx+head, body, len);
    struct ibv_sge segment = {.addr=(uintptr_t)tx, .length=head+len, .lkey=peer->mr->lkey};
    struct ibv_send_wr item = {.wr_id=2, .sg_list=&segment, .num_sge=1,
                               .opcode=IBV_WR_SEND, .send_flags=IBV_SEND_SIGNALED}, *bad = NULL;
    int rc = ibv_post_send(peer->qp, &item, &bad);
    if (!rc) peer->tx_live = true;
    return rc;
}

int theta_tb_poll(struct theta_tb *peer, size_t *rx_len) {
    if (!peer->qp) return -1;
    struct ibv_wc records[2];
    int ready = ibv_poll_cq(peer->cq, 2, records);
    if (ready < 0) return -1;
    int mask = 0;
    for (int i=0; i<ready; ++i) {
        if (records[i].status != IBV_WC_SUCCESS || records[i].qp_num != peer->qp->qp_num) return -1;
        if (records[i].wr_id == 1 && records[i].opcode == IBV_WC_RECV && peer->rx_live) {
            mask |= 1;
            peer->rx_live = false;
            *rx_len = records[i].byte_len;
        } else if (records[i].wr_id == 2 && records[i].opcode == IBV_WC_SEND && peer->tx_live) {
            mask |= 2;
            peer->tx_live = false;
        } else return -1;
    }
    return mask;
}

int theta_tb_received(struct theta_tb *peer, void *header, size_t head, void *body, size_t len) {
    if (!peer->qp || peer->rx_live || head > peer->size || len > peer->size-head) return EINVAL;
    memcpy(header, peer->buffer, head);
    memcpy(body, peer->buffer+head, len);
    return 0;
}


int theta_tb_register(struct theta_tb *peer, unsigned index, void *address, size_t bytes) {
    if (index >= 32 || peer->shared[index] || !address || !bytes || bytes > peer->max_mr_size)
        return EINVAL;
    peer->shared[index] = peer->api.reg_mr(peer->pd, address, bytes, IBV_ACCESS_LOCAL_WRITE);
    return peer->shared[index] ? 0 : EIO;
}

int theta_tb_post_shared(struct theta_tb *peer, unsigned index, size_t offset,
                         size_t len, bool receive) {
    if (!peer->qp || index >= 32 || !peer->shared[index] || !len || len > peer->size) return EINVAL;
    struct ibv_mr *mr = peer->shared[index];
    if (offset > mr->length || len > mr->length-offset) return EINVAL;
    struct ibv_sge segment = {
        .addr=(uintptr_t)mr->addr+offset, .length=len, .lkey=mr->lkey
    };
    int rc;
    if (receive) {
        if (peer->rx_live) return EBUSY;
        struct ibv_recv_wr item = {.wr_id=1, .sg_list=&segment, .num_sge=1}, *bad = NULL;
        rc = ibv_post_recv(peer->qp, &item, &bad);
        if (!rc) peer->rx_live = true;
    } else {
        if (peer->tx_live) return EBUSY;
        struct ibv_send_wr item = {.wr_id=2, .sg_list=&segment, .num_sge=1,
            .opcode=IBV_WR_SEND, .send_flags=IBV_SEND_SIGNALED}, *bad = NULL;
        rc = ibv_post_send(peer->qp, &item, &bad);
        if (!rc) peer->tx_live = true;
    }
    return rc;
}
