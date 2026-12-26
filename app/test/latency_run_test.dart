import 'package:child_emotion_demo/latency_run.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('skips warmup, stops at target, and reports percentiles', () {
    final run = LatencyRun(warmup: 2, target: 100);
    run.add(9999);
    run.add(9999);
    for (var i = 100; i >= 1; i--) {
      expect(run.isDone, isFalse);
      run.add(i.toDouble());
    }
    run.add(9999);
    expect(run.isDone, isTrue);
    expect(run.count, 100);
    expect(run.percentile(0.5), 50);
    expect(run.percentile(0.95), 95);
    expect(run.percentile(1), 100);
  });
}
