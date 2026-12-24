import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:mobile_scanner/mobile_scanner.dart';

const ink = Color(0xff151515);
const sun = Color(0xffefda88);
ThemeData workerTheme() => ThemeData(
  scaffoldBackgroundColor: Colors.white,
  colorScheme: const ColorScheme.light(
    primary: ink,
    onPrimary: Colors.white,
    secondary: ink,
    secondaryContainer: sun,
    onSecondaryContainer: ink,
    surface: Colors.white,
    onSurface: ink,
    onSurfaceVariant: Color(0xff555553),
    outline: Color(0xffbcbcb9),
    outlineVariant: Color(0xffe7e7e5),
  ),
  appBarTheme: const AppBarTheme(
    backgroundColor: ink,
    foregroundColor: Colors.white,
    scrolledUnderElevation: 0,
  ),
  filledButtonTheme: FilledButtonThemeData(
    style: FilledButton.styleFrom(
      backgroundColor: sun,
      foregroundColor: ink,
      minimumSize: const Size(48, 52),
      textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
    ),
  ),
  outlinedButtonTheme: OutlinedButtonThemeData(
    style: OutlinedButton.styleFrom(minimumSize: const Size(48, 48)),
  ),
);
void main() => runApp(
  MaterialApp(
    theme: workerTheme(),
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
      appBar: AppBar(
        centerTitle: false,
        titleSpacing: 24,
        title: const Row(
          children: [
            Icon(Icons.remove_circle_outline, color: sun, size: 28),
            SizedBox(width: 8),
            Text(
              'Theta',
              style: TextStyle(fontWeight: FontWeight.w600, letterSpacing: -.8),
            ),
          ],
        ),
      ),
      body: SafeArea(
        child: ListView(
          padding: EdgeInsets.zero,
          children: [
            Container(
              color: ink,
              padding: const EdgeInsets.fromLTRB(24, 36, 24, 30),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    node == null ? 'Bilgisayara bağlan' : 'Kaynak paylaşımı',
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 32,
                      letterSpacing: -1.2,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 12),
                  Row(
                    children: [
                      const Icon(Icons.circle, size: 9, color: sun),
                      const SizedBox(width: 9),
                      Expanded(
                        child: AnimatedSwitcher(
                          duration: MediaQuery.disableAnimationsOf(context)
                              ? Duration.zero
                              : const Duration(milliseconds: 220),
                          layoutBuilder: (current, previous) => Stack(
                            alignment: Alignment.centerLeft,
                            children: [...previous, ?current],
                          ),
                          child: SelectableText(
                            labels[state] ??
                                'PC’de ilk 12 haneyi doğrula\n$state',
                            key: ValueKey(state),
                            style: const TextStyle(
                              color: Colors.white,
                              fontSize: 15,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            Padding(
              padding: const EdgeInsets.all(24),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  SegmentedButton<bool>(
                    segments: const [
                      ButtonSegment(value: false, label: Text('Pasif')),
                      ButtonSegment(value: true, label: Text('Worker')),
                    ],
                    selected: {worker},
                    onSelectionChanged: locked
                        ? null
                        : (v) => setState(() => worker = v.first),
                  ),
                  const SizedBox(height: 12),
                  AnimatedSize(
                    alignment: Alignment.topCenter,
                    duration: MediaQuery.disableAnimationsOf(context)
                        ? Duration.zero
                        : const Duration(milliseconds: 260),
                    curve: Curves.easeOutCubic,
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        if (!worker)
                          const Padding(
                            padding: EdgeInsets.symmetric(vertical: 18),
                            child: Text(
                              'Bu modda işlem gücü veya aktarım belleği ayrılmaz.',
                            ),
                          ),
                        if (worker) ...[
                          SwitchListTile(
                            contentPadding: EdgeInsets.zero,
                            title: const Text('Yalnızca şarjdayken'),
                            value: charging,
                            onChanged: locked
                                ? null
                                : (v) => setState(() => charging = v),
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
                              child: const Text(
                                'Katılımı iptal et ve bağlantıyı kes',
                              ),
                            ),
                        ],
                      ],
                    ),
                  ),
                  const Divider(height: 40),
                  FilledButton.icon(
                    style: node == null
                        ? null
                        : FilledButton.styleFrom(
                            backgroundColor: ink,
                            foregroundColor: Colors.white,
                          ),
                    icon: const Icon(Icons.qr_code_scanner),
                    onPressed: locked ? null : scan,
                    label: Text(
                      node == null ? 'QR ile eşleştir' : 'Yeniden eşleştir',
                    ),
                  ),
                  TextButton(
                    onPressed: locked ? null : discover,
                    child: const Text('Yerel ağda davet ara'),
                  ),
                  if (node != null)
                    ExpansionTile(
                      tilePadding: EdgeInsets.zero,
                      title: const Text('Cihaz kimliği'),
                      children: [SelectableText(node!)],
                    ),
                  ExpansionTile(
                    tilePadding: EdgeInsets.zero,
                    title: const Text('Davet kodunu elle gir'),
                    children: [
                      TextField(
                        controller: invite,
                        enabled: !locked,
                        obscureText: true,
                        enableSuggestions: false,
                        autocorrect: false,
                        decoration: const InputDecoration(
                          labelText: 'Davet JSON',
                        ),
                      ),
                      TextButton(
                        onPressed: locked ? null : () => command('pair'),
                        child: const Text('Eşleştir'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
