# infer.cluster.v1

Kayıt, üyelik, heartbeat ve topoloji. [v1 sözleşme taslağı](../../../docs/protocol/v1.md)

`model-stage-v1` yeteneğini ilan eden worker’lar heartbeat üzerinden `Prepare`, `Start` ve `Cancel` alır ve aynı run kimliğiyle durum bildirir. C2, dosya akışına mTLS kimliği, güncel üyelik oturumu ve o worker’a atanmış rank eşleştiğinde izin verir. `ModelStageArtifact`, hazırlanmakta olan rank’ın planını, ağırlık parçasını ve geçici veri kanalı kimliğini akıtır. Worker plan özetini, stage ağırlık özetini doğrular.

Operatör, C2 veri dizinindeki `control.sock` üzerinden `model-prepare RUN NODE RANK SHA256 BUDGET BACKEND`, `model-start RUN`, `model-status RUN` ve `model-cancel RUN` komutlarını kullanır. Dosyalar `model-runs/RUN/RANK` altında operatör tarafından hazırlanır. Rezervasyonlar C2 lideri ve worker oturumu ömrüne bağlıdır.

`model-stage-rdma-v1`, worker derlemesinde Thunderbolt Verbs desteği bulunduğunu bildirir. RDMA planında worker, `Prepared` bildirmeden önce doğrulanmış manifestte kendi rank’ına atanan portları yerelde açar. Ranklar arası Verbs bağlantısı stage başlatıldıktan sonra mevcut mTLS veri kanalı üzerinden kurulur.
