/// Collects per-frame times for one measurement run, in memory only.
///
/// Only frames with a face count, because the CNN is skipped without one.
class LatencyRun {
  LatencyRun({this.warmup = 30, this.target = 300});

  /// Leading frames to discard while caches and clocks settle.
  final int warmup;
  final int target;
  final List<double> _samples = [];
  int _seen = 0;

  int get count => _samples.length;
  bool get isDone => count >= target;

  void add(double milliseconds) {
    if (isDone) return;
    if (_seen++ >= warmup) _samples.add(milliseconds);
  }

  /// Nearest-rank percentile, [p] from 0 to 1.
  double percentile(double p) {
    if (_samples.isEmpty) throw StateError('No samples');
    final sorted = [..._samples]..sort();
    final rank = (p * sorted.length).ceil().clamp(1, sorted.length);
    return sorted[rank - 1];
  }

  String get summary =>
      'n=$count  median ${percentile(0.5).toStringAsFixed(1)} ms  '
      'p95 ${percentile(0.95).toStringAsFixed(1)} ms  '
      'max ${percentile(1).toStringAsFixed(1)} ms';
}
