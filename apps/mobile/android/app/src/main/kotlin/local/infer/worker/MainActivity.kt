package local.infer.worker

import android.content.*
import android.os.BatteryManager
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.Handler
import android.os.Looper
import android.security.keystore.*
import android.util.Base64
import androidx.annotation.Keep
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.*
import java.net.*
import java.security.*
import java.security.cert.CertificateFactory
import java.security.cert.X509Certificate
import java.security.spec.ECGenParameterSpec
import java.util.UUID
import javax.net.ssl.*
import org.bouncycastle.asn1.x500.X500Name
import org.bouncycastle.operator.jcajce.JcaContentSignerBuilder
import org.bouncycastle.pkcs.jcajce.JcaPKCS10CertificationRequestBuilder
import org.json.JSONObject
import kotlin.concurrent.thread

private fun keyStore() = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
private fun encode(data: ByteArray) = Base64.encodeToString(data, Base64.NO_WRAP)
private fun parseCert(text: String) = CertificateFactory.getInstance("X.509")
    .generateCertificate(Base64.decode(text, Base64.DEFAULT).inputStream()) as X509Certificate

@Keep
class NativeWorker internal constructor(private val ctx: Context, private val alias: String, private val ledger: MemoryLedger, val notifyState: (String) -> Unit) {
    companion object { init { System.loadLibrary("infer_mobile_ffi") } }
    external fun start(config: String): Boolean
    external fun stop()
    fun event(state: String) = notifyState(state)
    fun sign(bytes: ByteArray): ByteArray? = runCatching {
        Signature.getInstance("SHA256withECDSA").run {
            initSign(keyStore().getKey(alias, null) as PrivateKey)
            update(bytes)
            sign()
        }
    }.getOrNull()
    fun available(): Long {
        val view = ledger.view()
        // The worker protocol reports one payload size. We budget both directions.
        return view.transfer + view.free / 2
    }
    fun reserveMemory(network: Long, tensors: Long): Long = runCatching {
        ledger.reserve(Allocation(tx = network, rx = network, tensors = tensors))
    }.getOrDefault(0L)
    fun releaseMemory(id: Long) = ledger.release(id)
    private fun level(name: String) = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        ?.getIntExtra(name, -1) ?: -1
    fun battery() = ctx.getSystemService(BatteryManager::class.java)
        .getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY).let { if (it in 0..100) it else -1 }
    fun charging() = level(BatteryManager.EXTRA_PLUGGED).coerceAtMost(1)
    fun temperature() = level(BatteryManager.EXTRA_TEMPERATURE).let { if (it == -1) Int.MIN_VALUE else it * 100 }
}

class MainActivity : FlutterActivity() {
    private val prefs by lazy { getSharedPreferences("identity", MODE_PRIVATE) }
    private lateinit var channel: MethodChannel
    private var visible = false
    private var pairing = false
    private val observer: (String) -> Unit = {
        if (it == "memory-update") channel.invokeMethod("memory", WorkerService.memory(this, 32, true))
        else channel.invokeMethod("event", it)
    }

    override fun onResume() {
        super.onResume()
        visible = true
    }
    override fun onPause() {
        visible = false
        super.onPause()
    }

    override fun cleanUpFlutterEngine(engine: FlutterEngine) {
        if (WorkerService.observer === observer) WorkerService.observer = null
        channel.setMethodCallHandler(null)
        super.cleanUpFlutterEngine(engine)
    }

    // Show only untrusted service names. The signed connection still requires a QR.
    private fun discover(result: MethodChannel.Result) {
        val nsd = getSystemService(NsdManager::class.java)
        val found = java.util.concurrent.ConcurrentSkipListSet<String>()
        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(type: String) {}
            override fun onDiscoveryStopped(type: String) {}
            override fun onStartDiscoveryFailed(type: String, code: Int) {}
            override fun onStopDiscoveryFailed(type: String, code: Int) {}
            override fun onServiceFound(info: NsdServiceInfo) {
                val name = info.serviceName
                if (found.size < 16 && name.matches(Regex("infer-[a-f0-9]{16}"))) found.add(name)
            }
            override fun onServiceLost(info: NsdServiceInfo) { found.remove(info.serviceName) }
        }
        nsd.discoverServices("_infer-pair._tcp.", NsdManager.PROTOCOL_DNS_SD, listener)
        Handler(Looper.getMainLooper()).postDelayed({
            runCatching { nsd.stopServiceDiscovery(listener) }
            result.success(found.toList())
        }, 3500)
    }

    // ADB writes to this app's private cache through run-as on debug devices.
    // Never accept credentials from extras on the exported launcher activity.
    private fun takeUsbInvite(): String? {
        if (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE == 0) return null
        val file = File(cacheDir, "theta.invite.json")
        if (!file.isFile) return null
        return try {
            if (WorkerService.active || pairing || file.length() !in 1L..16384L ||
                System.currentTimeMillis() - file.lastModified() !in 0L..120000L) null
            else file.readText()
        } finally {
            file.delete()
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        takeUsbInvite()?.let { channel.invokeMethod("usbInvite", it) }
    }

    override fun configureFlutterEngine(engine: FlutterEngine) {
        super.configureFlutterEngine(engine)
        channel = MethodChannel(engine.dartExecutor.binaryMessenger, "local.infer.worker/v1")
        WorkerService.observer = observer
        channel.setMethodCallHandler { call, result ->
            try {
                when (call.method) {
                    "discover" -> discover(result)
                    "memory" -> result.success(WorkerService.memory(this,
                        requireNotNull(call.argument<Int>("mib")), call.argument<Boolean>("automatic") == true))
                    "status" -> result.success(WorkerService.status(this, prefs.getString("node", null)) +
                        ("usbInvite" to takeUsbInvite()))
                    "pair" -> {
                        check(!pairing && !WorkerService.active)
                        val doc = JSONObject(call.arguments as String)
                        pairing = true
                        thread {
                            val outcome = runCatching { enroll(doc) }
                            runOnUiThread {
                                pairing = false
                                outcome.fold({ result.success(it) }, { result.error("pair", "Eşleşme başarısız", null) })
                            }
                        }
                    }
                    "start" -> {
                        check(visible && !pairing && !WorkerService.active)
                        check(prefs.contains("alias"))
                        WorkerService.launch(this, call.argument<Boolean>("charging") ?: true,
                            requireNotNull(call.argument<Int>("mib")), call.argument<String>("backend") ?: "auto",
                            call.argument<Boolean>("automatic") == true)
                        result.success(true)
                        if (android.os.Build.VERSION.SDK_INT >= 33 &&
                            checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) !=
                            android.content.pm.PackageManager.PERMISSION_GRANTED) {
                            runCatching { requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 42) }
                        }
                    }
                    "stop" -> {
                        stopService(Intent(this, WorkerService::class.java))
                        result.success(null)
                    }
                    else -> result.notImplemented()
                }
            } catch (e: Exception) { result.error("state", "Cihaz koşullarını kontrol edin", null) }
        }
    }

    private fun enroll(doc: JSONObject): String {
        require(doc.getInt("v") == 1)
        val address = doc.getString("address")
        val host = address.substringBeforeLast(':')
        val port = address.substringAfterLast(':').toInt()
        val ca = parseCert(doc.getString("ca"))
        val roots = KeyStore.getInstance(KeyStore.getDefaultType()).apply {
            load(null, null)
            setCertificateEntry("ca", ca)
        }
        val trust = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm()).apply { init(roots) }
        val tls = SSLContext.getInstance("TLS").apply { init(null, trust.trustManagers, null) }
        val alias = UUID.randomUUID().toString()
        val pair = KeyPairGenerator.getInstance("EC", "AndroidKeyStore").run {
            initialize(KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_SIGN)
                .setAlgorithmParameterSpec(ECGenParameterSpec("secp256r1"))
                .setDigests(KeyProperties.DIGEST_SHA256).build())
            generateKeyPair()
        }
        try {
            val csr = JcaPKCS10CertificationRequestBuilder(X500Name("CN=worker"), pair.public)
                .build(JcaContentSignerBuilder("SHA256withECDSA").build(pair.private)).encoded
            val digest = MessageDigest.getInstance("SHA-256").digest(csr).joinToString("") { "%02x".format(it) }
            runOnUiThread { channel.invokeMethod("event", digest) }
            val data = JSONObject().put("csr", encode(csr)).put("code", doc.getString("code")).toString().toByteArray()
            val cert = Socket().use { raw ->
                raw.connect(InetSocketAddress(host.removeSurrounding("[", "]"), port), 8000)
                raw.soTimeout = 130000
                (tls.socketFactory.createSocket(raw, "c2.infer", port, true) as SSLSocket).use { socket ->
                    socket.sslParameters = socket.sslParameters.apply { endpointIdentificationAlgorithm = "HTTPS" }
                    socket.startHandshake()
                    DataOutputStream(socket.outputStream).apply { writeInt(data.size); write(data); flush() }
                    val input = DataInputStream(socket.inputStream)
                    val size = input.readInt()
                    require(size in 1..8192)
                    val bytes = ByteArray(size)
                    input.readFully(bytes)
                    parseCert(JSONObject(String(bytes)).getString("certificate"))
                }
            }
            cert.verify(ca.publicKey)
            cert.checkValidity()
            require(cert.publicKey.encoded.contentEquals(pair.public.encoded))
            val node = cert.subjectX500Principal.name.removePrefix("CN=")
            require(node.matches(Regex("[a-f0-9]{32}")))
            val old = prefs.getString("alias", null)
            check(prefs.edit().putString("alias", alias).putString("node", node)
                .putString("address", "$host:18444").putString("cert", encode(cert.encoded))
                .putString("ca", encode(ca.encoded)).commit())
            if (old != null) runCatching { keyStore().deleteEntry(old) }
            return node
        } catch (e: Exception) {
            keyStore().deleteEntry(alias)
            throw e
        }
    }
}
