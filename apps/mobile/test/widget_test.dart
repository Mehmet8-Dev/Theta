import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:worker/main.dart';

void main() {
  testWidgets('Only an enabled worker starts with a budget and can stop', (
    tester,
  ) async {
    final calls = <MethodCall>[];
    tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
      const MethodChannel('local.infer.worker/v1'),
      (call) async {
        calls.add(call);
        if (call.method == 'status') {
          return {
            'node': 'worker',
            'running': false,
            'state': 'paused',
            'charging': true,
            'mib': 128,
          };
        }
        if (call.method == 'start') return true;
        return null;
      },
    );
    await tester.pumpWidget(
      MaterialApp(theme: workerTheme(), home: const WorkerPage()),
    );
    await tester.pumpAndSettle();
    expect(calls.single.method, 'status');
    expect(find.text('Başlat'), findsNothing);
    await tester.tap(find.text('Worker'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Vulkan'));
    await tester.tap(find.text('Vulkan'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Başlat'));
    await tester.tap(find.text('Başlat'));
    await tester.pumpAndSettle();
    expect(calls.last.arguments, {
      'charging': true,
      'mib': 128,
      'backend': 'vulkan',
      'automatic': true,
    });
    await tester.tap(find.text('Durdur'));
    await tester.pumpAndSettle();
    expect(calls.last.method, 'stop');
  });

  testWidgets(
    'Reopening controls restores the service without starting another worker',
    (tester) async {
      const channel = MethodChannel('local.infer.worker/v1');
      final calls = <String>[];
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(channel, (
        call,
      ) async {
        calls.add(call.method);
        return {
          'node': 'worker',
          'running': true,
          'state': 'ready',
          'charging': false,
          'mib': 1024,
          'automatic': false,
          'memory': {
            'maximum': 4096,
            'effective': 768 << 20,
            'recommended': 512 << 20,
            'reason': 'system',
            'model': 640 << 20,
            'transfer': 32 << 20,
          },
          'backend': 'auto',
          'selected': 'vulkan:0',
        };
      });
      await tester.pumpWidget(
        MaterialApp(theme: workerTheme(), home: const WorkerPage()),
      );
      await tester.pumpAndSettle();
      expect(find.text('Hazır'), findsOneWidget);
      expect(find.text('Hesaplama · Vulkan GPU'), findsOneWidget);
      expect(find.text('Theta bellek bütçesi · 1024 MiB'), findsOneWidget);
      expect(find.text('Öneri 512 MiB · Etkin 768 MiB'), findsOneWidget);
      expect(
        find.text('Ayrılan · Model 640 MiB · Worker 32 MiB'),
        findsOneWidget,
      );
      expect(tester.widget<Slider>(find.byType(Slider)).onChanged, isNull);
      expect(find.text('Durdur'), findsOneWidget);
      expect(
        tester.widget<SwitchListTile>(find.byType(SwitchListTile)).value,
        isFalse,
      );
      expect(calls, ['status']);
      await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
        channel.name,
        const StandardMethodCodec().encodeMethodCall(
          const MethodCall('event', 'power'),
        ),
        (_) {},
      );
      await tester.pumpAndSettle();
      expect(find.text('Başlat'), findsOneWidget);
      expect(find.text('Şarj kesildi · Durduruldu'), findsOneWidget);
    },
  );

  testWidgets('Button face depresses six pixels without moving its hit area', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        theme: workerTheme(),
        home: Scaffold(
          body: Center(
            child: FilledButton(onPressed: () {}, child: const Text('Başlat')),
          ),
        ),
      ),
    );
    final label = find.text('Başlat');
    final button = find.byType(FilledButton);
    final before = tester.getCenter(label);
    final bounds = tester.getRect(button);
    final touch = await tester.startGesture(before);
    await tester.pumpAndSettle();
    expect(tester.getCenter(label), before + const Offset(0, 6));
    expect(tester.getRect(button), bounds);
    await touch.up();
    await tester.pumpAndSettle();
    expect(tester.getCenter(label), before);
  });

  for (final accept in [false, true]) {
    testWidgets('USB pairing requires an explicit phone decision ($accept)', (
      tester,
    ) async {
      const channel = MethodChannel('local.infer.worker/v1');
      const invitation =
          '{"v":1,"address":"192.168.1.20:18443","code":"PRIVATE"}';
      final calls = <String>[];
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(channel, (
        call,
      ) async {
        calls.add(call.method);
        if (call.method == 'status') {
          return {
            'node': null,
            'running': false,
            'state': 'paused',
            'charging': true,
            'mib': 128,
            'usbInvite': invitation,
          };
        }
        expect(call.method, 'pair');
        expect(call.arguments, invitation);
        return 'test-node';
      });
      await tester.pumpWidget(
        MaterialApp(theme: workerTheme(), home: const WorkerPage()),
      );
      await tester.pumpAndSettle();
      expect(find.textContaining('192.168.1.20'), findsOneWidget);
      expect(find.textContaining('PRIVATE'), findsNothing);
      expect(calls, ['status']);
      await tester.tap(find.text(accept ? 'Katıl' : 'Vazgeç'));
      await tester.pumpAndSettle();
      expect(calls, ['status', if (accept) 'pair']);
      expect(find.text('Başlat'), accept ? findsOneWidget : findsNothing);
    });
  }
}
