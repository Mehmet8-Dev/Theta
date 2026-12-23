import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:mobile_scanner/mobile_scanner.dart';

void main() => runApp(
  MaterialApp(
    theme: ThemeData(colorSchemeSeed: const Color(0xff006954)),
    debugShowCheckedModeBanner: false,
    home: const WorkerPage(),
  ),
);

class WorkerPage extends StatefulWidget {
  const WorkerPage({super.key});
  @override
  State<WorkerPage> createState() => _WorkerPageState();
}

class _WorkerPageState extends State<WorkerPage> {
  static const bridge = MethodChannel('local.infer.worker/v1');
  bool worker = false, charging = true, running = false, busy = false;
  int limit = 128;
  String? node;
  String state = 'paused';
  final invite = TextEditingController();
  static const labels = {
    'paused': 'Duraklatıldı',
    'ready': 'Hazır',
    'prepared': 'Plan hazır',
    'running': 'Aktarım sürüyor',
    'connecting': 'Bağlanıyor',
    'failed': 'Koşu başarısız',
    'completed': 'Koşu tamamlandı',
    'offline': 'Bağlantı kesildi · Tekrar deneniyor',
    'power': 'Şarj kesildi · Durduruldu',
    'error': 'Bağlantı reddedildi',
    'cancelled': 'Koşu iptal edildi',
    'pair': 'Onay bekleniyor',
  };
  @override
  void initState() {
    super.initState();
    bridge.setMethodCallHandler((call) async {
      if (call.method == 'event' && mounted) {
        setState(() {
          state = call.arguments as String;
          if (['paused', 'power', 'error'].contains(state)) running = false;
        });
      }
    });
    bridge.invokeMethod<String>('status').then((id) {
      if (mounted) setState(() => node = id);
    });
  }

  @override
  void dispose() {
    bridge.setMethodCallHandler(null);
    invite.dispose();
    super.dispose();
  }

  Future<void> command(String action) async {
    setState(() {
      busy = true;
      if (action == 'pair') state = 'pair';
    });
    try {
      if (action == 'pair') {
        final id = await bridge.invokeMethod<String>(
          'pair',
          invite.text.trim(),
        );
        invite.clear();
        node = id;
        state = 'paused';
      } else if (action == 'start') {
        running = true;
        state = 'connecting';
        await bridge.invokeMethod<bool>('start', {
          'mib': limit,
          'charging': charging,
        });
      } else {
        await bridge.invokeMethod<void>('stop');
        running = false;
        state = 'paused';
      }
    } on PlatformException catch (e) {
      running = false;
      state = 'paused';
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text(e.message ?? 'İşlem başarısız')));
      }
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Future<void> discover() async {
    setState(() => busy = true);
    try {
      final names = await bridge.invokeListMethod<String>('discover') ?? [];
      if (!mounted) return;
      final message = names.isEmpty
          ? 'Açık davet bulunamadı. QR ile deneyin.'
          : 'Bulunan davetler · QR ile doğrulayın\n${names.join("\n")}';
      ScaffoldMessenger.of(
        context,
      ).showSnackBar(SnackBar(content: Text(message)));
    } on PlatformException {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Ağ taranamadı. QR ile deneyin.')),
        );
      }
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Future<void> scan() async {
    bool done = false;
    final text = await Navigator.push<String>(
      context,
      MaterialPageRoute(
        builder: (ctx) => Scaffold(
          appBar: AppBar(title: const Text('C2 davetini okut')),
          body: MobileScanner(
            onDetect: (capture) {
              final code = capture.barcodes.firstOrNull?.rawValue;
              if (!done && code != null) {
                done = true;
                Navigator.pop(ctx, code);
              }
            },
          ),
        ),
      ),
    );
    if (text != null && mounted) {
      invite.text = text;
      await command('pair');
    }
  }

  @override
  Widget build(BuildContext context) {
    final locked = running || busy;
    return Scaffold(
      appBar: AppBar(title: const Text('Θ Theta  /  Cihaz')),
      body: ListView(
        padding: const EdgeInsets.all(22),
        children: [
          Text(
            node == null ? 'Bilgisayara bağlan' : 'Kaynak paylaşımı',
            style: Theme.of(context).textTheme.headlineMedium,
          ),
          const SizedBox(height: 16),
          if (node != null) SelectableText('Cihaz · $node'),
          Card.filled(
            child: Padding(
              padding: const EdgeInsets.all(18),
              child: SelectableText(
                labels[state] ?? 'PC’de ilk 12 haneyi doğrula\n$state',
              ),
            ),
          ),
          const SizedBox(height: 18),
          SegmentedButton<bool>(
            segments: const [
              ButtonSegment(value: false, label: Text('İstemci')),
              ButtonSegment(value: true, label: Text('Worker')),
            ],
            selected: {worker},
            onSelectionChanged: locked
                ? null
                : (v) => setState(() => worker = v.first),
          ),
          if (!worker)
            const Padding(
              padding: EdgeInsets.symmetric(vertical: 18),
              child: Text('Bu modda işlem gücü veya aktarım belleği ayrılmaz.'),
            ),
          if (worker) ...[
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Yalnızca şarjdayken'),
              value: charging,
              onChanged: locked ? null : (v) => setState(() => charging = v),
            ),
            Text('Aktarım belleği · $limit MiB'),
            Slider(
              value: limit.toDouble(),
              min: 32,
              max: 512,
              divisions: 15,
              onChanged: locked
                  ? null
                  : (v) => setState(() => limit = v.round()),
            ),
            const Text(
              'Ekran kapanırsa veya uygulamadan çıkarsanız worker durur.',
            ),
            const SizedBox(height: 12),
            FilledButton(
              onPressed: busy || node == null
                  ? null
                  : () => command(running ? 'stop' : 'start'),
              child: Text(running ? 'Duraklat' : 'Başlat'),
            ),
            if (running)
              OutlinedButton(
                onPressed: busy ? null : () => command('stop'),
                child: const Text('Katılımı iptal et ve bağlantıyı kes'),
              ),
          ],
          const Divider(height: 36),
          OutlinedButton.icon(
            icon: const Icon(Icons.qr_code_scanner),
            onPressed: locked ? null : scan,
            label: Text(node == null ? 'QR ile eşleştir' : 'Yeniden eşleştir'),
          ),
          TextButton(
            onPressed: locked ? null : discover,
            child: const Text('Yerel ağda davet ara'),
          ),
          ExpansionTile(
            title: const Text('Davet kodunu elle gir'),
            children: [
              TextField(
                controller: invite,
                enabled: !locked,
                obscureText: true,
                enableSuggestions: false,
                autocorrect: false,
                decoration: const InputDecoration(labelText: 'Davet JSON'),
              ),
              TextButton(
                onPressed: locked ? null : () => command('pair'),
                child: const Text('Eşleştir'),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
