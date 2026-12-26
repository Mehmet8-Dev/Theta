import 'dart:convert';
import 'dart:ui' show ImageFilter;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:mobile_scanner/mobile_scanner.dart';

const ink = Color(0xff151515);
const sun = Color(0xffefda88);

String pairingMessage(String digest) {
  if (!RegExp(r'^[0-9a-f]{64}$').hasMatch(digest)) return digest;
  final lines = [
    for (var start = 0; start < 64; start += 16)
      [
        for (var i = start; i < start + 16; i += 4) digest.substring(i, i + 4),
      ].join(' '),
  ];
  return "PC’de aynıysa onayla\n${lines.join('\n')}";
}

// Fixed hit area. Only the button face and its label move.
ButtonStyle actionStyle({bool secondary = false}) {
  const radius = BorderRadius.all(Radius.circular(16));
  return FilledButton.styleFrom(
    shape: const RoundedRectangleBorder(borderRadius: radius),
    minimumSize: const Size(48, 60),
    padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 12),
    backgroundColor: Colors.transparent,
    disabledBackgroundColor: Colors.transparent,
    foregroundColor: secondary ? Colors.white : ink,
    disabledForegroundColor: const Color(0xff70706d),
    elevation: 0,
    shadowColor: Colors.transparent,
    textStyle: const TextStyle(
      fontFamily: 'Roboto',
      fontSize: 17,
      fontWeight: FontWeight.w700,
    ),
    backgroundBuilder: (context, states, child) {
      final down = states.contains(WidgetState.pressed);
      final disabled = states.contains(WidgetState.disabled);
      final face = disabled
          ? const Color(0xffededeb)
          : secondary
          ? const Color(0xff292929)
          : sun;
      final base = disabled
          ? const Color(0xffd4d4d2)
          : secondary
          ? const Color(0xff090909)
          : const Color(0xffbba042);
      return Stack(
        fit: StackFit.passthrough,
        children: [
          Positioned.fill(
            top: 6,
            child: DecoratedBox(
              decoration: BoxDecoration(color: base, borderRadius: radius),
            ),
          ),
          AnimatedPadding(
            duration: MediaQuery.disableAnimationsOf(context)
                ? Duration.zero
                : Duration(milliseconds: down ? 55 : 110),
            curve: Curves.easeOut,
            padding: EdgeInsets.only(top: down ? 6 : 0, bottom: down ? 0 : 6),
            child: DecoratedBox(
              decoration: BoxDecoration(color: face, borderRadius: radius),
              child: child,
            ),
          ),
        ],
      );
    },
  );
}

class _FrostHeader extends StatelessWidget {
  final Widget child;
  const _FrostHeader({required this.child});
  @override
  Widget build(BuildContext context) => ColoredBox(
    color: ink,
    child: Stack(
      children: [
        for (final diameter in [198.0, 160.0, 122.0])
          Positioned(
            top: 32 - (diameter - 122) / 2,
            right: 38 - (diameter - 122) / 2,
            child: Container(
              width: diameter,
              height: diameter,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: diameter == 122 ? sun : null,
                border: Border.all(
                  color: sun.withValues(alpha: diameter == 198 ? 0.18 : 0.35),
                ),
              ),
            ),
          ),
        Padding(
          padding: const EdgeInsets.fromLTRB(18, 12, 18, 22),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Padding(
                padding: EdgeInsets.only(left: 6),
                child: Row(
                  children: [
                    Text(
                      'Θ',
                      style: TextStyle(
                        fontFamily: 'serif',
                        color: sun,
                        fontSize: 40,
                        height: 1,
                      ),
                    ),
                    SizedBox(width: 8),
                    Text(
                      'Theta',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 22,
                        fontWeight: FontWeight.w700,
                        letterSpacing: -.8,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),
              ClipRRect(
                borderRadius: BorderRadius.circular(24),
                child: BackdropFilter(
                  filter: ImageFilter.blur(sigmaX: 22, sigmaY: 22),
                  child: Container(
                    width: double.infinity,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 20,
                      vertical: 22,
                    ),
                    decoration: BoxDecoration(
                      color: const Color(0xad303030),
                      borderRadius: BorderRadius.circular(24),
                      border: Border.all(color: Colors.white24),
                    ),
                    child: child,
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    ),
  );
}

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
  filledButtonTheme: FilledButtonThemeData(style: actionStyle()),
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
  bool automatic = true;
  Map<dynamic, dynamic> memory = {};
  int revision = 0;

  Future<void> previewBudget() async {
    final request = ++revision;
    try {
      final data = await bridge.invokeMapMethod<String, dynamic>('memory', {
        'mib': limit,
        'automatic': automatic,
      });
      if (mounted && request == revision && data != null && !running) {
        setState(() => memory = data);
      }
    } on PlatformException {
      if (mounted && request == revision) setState(() => memory = {});
    }
  }

  Widget budgetControls(bool locked) {
    final max = (memory['maximum'] as int? ?? limit).clamp(limit, 2147483647);
    String mib(String key) =>
        ((memory[key] as int? ?? 0) / 1048576).toStringAsFixed(0);
    final reason = const {
      'pressure': 'Bellek baskısı · Yeni işler bekletiliyor',
      'user': 'Kullanıcı tavanı',
      'auto': 'Otomatik sınır',
      'system': 'Sistem için ayrılan pay',
      'unknown': 'Bellek bilgisi alınamadı',
    }[memory['reason']];
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Text('Theta bellek bütçesi · $limit MiB'),
        const SizedBox(height: 8),
        SegmentedButton<bool>(
          showSelectedIcon: false,
          segments: const [
            ButtonSegment(value: true, label: Text('Otomatik')),
            ButtonSegment(value: false, label: Text('Manuel')),
          ],
          selected: {automatic},
          onSelectionChanged: locked
              ? null
              : (values) {
                  setState(() => automatic = values.single);
                  previewBudget();
                },
        ),
        const SizedBox(height: 8),
        Text(
          automatic
              ? 'Kullanıcı tavanı · Otomatik öneri bu sınırı aşmaz'
              : 'Kullanıcı tavanı · Sistem payı korunur',
        ),
        Slider(
          value: limit.toDouble(),
          min: 32,
          max: max.toDouble(),
          label: '$limit MiB',
          onChanged: locked || max <= 32
              ? null
              : (v) => setState(() => limit = v.round()),
          onChangeEnd: locked ? null : (_) => previewBudget(),
        ),
        if (memory.isNotEmpty) ...[
          Text(
            'RAM ${mib("total")} MiB · Kullanılabilir ${mib("available")} MiB',
          ),
          Text(
            'Eşik ${mib("threshold")} MiB · Güvenlik payı ${mib("margin")} MiB',
          ),
          Text(
            'Öneri ${mib("recommended")} MiB · Etkin ${mib("effective")} MiB',
          ),
          Text(
            'Ayrılan · Model ${mib("model")} MiB · Worker ${mib("transfer")} MiB',
          ),
          if (reason != null) Text(reason),
        ],
        const SizedBox(height: 12),
      ],
    );
  }

  String backend = 'auto';
  String? selected;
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
    'memory': 'Bellek baskısı nedeniyle durduruldu',
    'power': 'Şarj kesildi · Durduruldu',
    'error': 'Worker başlatılamadı veya bağlantı reddedildi',
    'cancelled': 'Koşu iptal edildi',
    'pair': 'Onay bekleniyor',
  };
  @override
  void initState() {
    super.initState();
    bridge.setMethodCallHandler((call) async {
      if (call.method == 'memory' && mounted && running) {
        setState(() => memory = call.arguments as Map);
      }
      if (call.method == 'usbInvite' && mounted) {
        await confirmUsb(call.arguments as String);
      }
      if (call.method == 'event' && mounted) {
        setState(() {
          final event = call.arguments as String;
          if (event.startsWith('backend=')) {
            selected = event.substring(8);
            return;
          }
          state = event;
          if (['paused', 'power', 'memory', 'error'].contains(state)) {
            running = false;
          }
        });
      }
    });
    bridge.invokeMapMethod<String, dynamic>('status').then((snapshot) {
      if (!mounted || snapshot == null) return;
      setState(() {
        node = snapshot['node'] as String?;
        running = snapshot['running'] == true;
        worker = running;
        state = snapshot['state'] as String;
        charging = snapshot['charging'] as bool;
        limit = snapshot['mib'] as int;
        memory = snapshot['memory'] as Map? ?? {};
        automatic = snapshot['automatic'] as bool? ?? true;
        backend = snapshot['backend'] as String? ?? 'auto';
        selected = snapshot['selected'] as String?;
      });
      final usb = snapshot['usbInvite'] as String?;
      if (usb != null) confirmUsb(usb);
    });
  }

  Future<void> confirmUsb(String text) async {
    if (busy || running) return;
    final dynamic doc;
    try {
      doc = jsonDecode(text);
    } on FormatException {
      return;
    }
    if (doc is! Map || doc['v'] != 1 || doc['address'] is! String) return;
    setState(() => busy = true);
    final accepted = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('USB üzerinden eşleştir'),
        content: Text(
          "${doc['address']} adresindeki sunucuya katılmak istiyor musunuz?${node == null ? '' : ' Mevcut cihaz kimliği değişecek.'}",
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('Vazgeç'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('Katıl'),
          ),
        ],
      ),
    );
    if (!mounted) return;
    setState(() => busy = false);
    if (accepted != true || running) return;
    await command('pair', usbInvite: text);
  }

  @override
  void dispose() {
    bridge.setMethodCallHandler(null);
    invite.dispose();
    super.dispose();
  }

  Future<void> command(String action, {String? usbInvite}) async {
    setState(() {
      busy = true;
      if (action == 'pair') state = 'pair';
    });
    try {
      if (action == 'pair') {
        final id = await bridge.invokeMethod<String>(
          'pair',
          usbInvite ?? invite.text.trim(),
        );
        if (!mounted) return;
        invite.clear();
        node = id;
        if (usbInvite != null) worker = true;
        state = 'paused';
      } else if (action == 'start') {
        running = true;
        selected = null;
        state = 'connecting';
        await bridge.invokeMethod<bool>('start', {
          'mib': limit,
          'automatic': automatic,
          'backend': backend,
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
      backgroundColor: ink,
      body: SafeArea(
        child: ColoredBox(
          color: Colors.white,
          child: ListView(
            padding: EdgeInsets.zero,
            children: [
              _FrostHeader(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      node == null ? 'Bilgisayara bağlan' : 'Kaynak paylaşımı',
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 29,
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
                              labels[state] ?? pairingMessage(state),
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
                      style: SegmentedButton.styleFrom(
                        minimumSize: const Size(48, 48),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(15),
                        ),
                        selectedBackgroundColor: sun,
                        selectedForegroundColor: ink,
                      ),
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
                            Text(
                              running && selected != null
                                  ? 'Hesaplama · ${selected!.startsWith("vulkan")
                                        ? "Vulkan GPU"
                                        : selected == "cpu:theta"
                                        ? "CPU"
                                        : "Kullanılamıyor"}'
                                  : 'Hesaplama',
                            ),
                            const SizedBox(height: 8),
                            SegmentedButton<String>(
                              showSelectedIcon: false,
                              segments: const [
                                ButtonSegment(
                                  value: 'auto',
                                  label: Text('Oto'),
                                ),
                                ButtonSegment(
                                  value: 'vulkan',
                                  label: Text('Vulkan'),
                                ),
                                ButtonSegment(value: 'cpu', label: Text('CPU')),
                              ],
                              selected: {backend},
                              onSelectionChanged: locked
                                  ? null
                                  : (values) =>
                                        setState(() => backend = values.single),
                            ),
                            const SizedBox(height: 16),
                            budgetControls(locked),
                            const Text(
                              'Worker arka planda da çalışır. Buradan veya bildirimden durdurabilirsiniz.',
                            ),
                            const SizedBox(height: 12),
                            FilledButton(
                              onPressed: busy || node == null
                                  ? null
                                  : () => command(running ? 'stop' : 'start'),
                              child: Text(running ? 'Durdur' : 'Başlat'),
                            ),
                          ],
                        ],
                      ),
                    ),
                    const Divider(height: 40),
                    FilledButton.icon(
                      style: node == null ? null : actionStyle(secondary: true),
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
      ),
    );
  }
}
