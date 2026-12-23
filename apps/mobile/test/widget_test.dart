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
        if (call.method == 'status') return 'worker';
        if (call.method == 'start') return true;
        return null;
      },
    );
    await tester.pumpWidget(const MaterialApp(home: WorkerPage()));
    await tester.pumpAndSettle();
    expect(calls.single.method, 'status');
    expect(find.text('Başlat'), findsNothing);
    await tester.tap(find.text('Worker'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Başlat'));
    await tester.tap(find.text('Başlat'));
    await tester.pumpAndSettle();
    expect(calls.last.arguments, {'charging': true, 'mib': 128});
    await tester.tap(find.text('Duraklat'));
    await tester.pumpAndSettle();
    expect(calls.last.method, 'stop');
  });
}
