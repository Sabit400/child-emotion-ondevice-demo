import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' show Rect;

const int modelSize = 48;

/// Turns a face box into the 48x48 gray image the CNN expects.
///
/// [bgra] is a camera frame (4 bytes per pixel, [bytesPerRow] may include
/// padding). [face] is normalized (0-1) with a top-left origin. The crop is a
/// square around the face, average-pooled; parts outside the frame repeat the
/// nearest edge pixel. Returned values are 0-255.
Float32List cropFaceToGray(
  Uint8List bgra, {
  required int width,
  required int height,
  required int bytesPerRow,
  required Rect face,
}) {
  final side = math.max(face.width * width, face.height * height);
  final left = face.center.dx * width - side / 2;
  final top = face.center.dy * height - side / 2;
  final cell = side / modelSize;
  final samples = math.max(1, math.min(4, cell.ceil()));
  final out = Float32List(modelSize * modelSize);
  for (var row = 0; row < modelSize; row++) {
    for (var col = 0; col < modelSize; col++) {
      var sum = 0.0;
      for (var sy = 0; sy < samples; sy++) {
        final y = (top + (row + (sy + 0.5) / samples) * cell).floor().clamp(
          0,
          height - 1,
        );
        for (var sx = 0; sx < samples; sx++) {
          final x = (left + (col + (sx + 0.5) / samples) * cell).floor().clamp(
            0,
            width - 1,
          );
          final i = y * bytesPerRow + x * 4;
          sum += 0.114 * bgra[i] + 0.587 * bgra[i + 1] + 0.299 * bgra[i + 2];
        }
      }
      out[row * modelSize + col] = sum / (samples * samples);
    }
  }
  return out;
}
