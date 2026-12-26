// Cuts 48x48 gray face crops from videos, using the same detector (Apple Vision)
// and the same crop as the app (app/lib/face_crop.dart).
// Usage: face_crops OUT_DIR FRAMES_PER_VIDEO video.mp4 ...
import AVFoundation
import ImageIO
import UniformTypeIdentifiers
import Vision

let size = 48

func largestFace(_ image: CGImage) throws -> CGRect? {
  let request = VNDetectFaceRectanglesRequest()
  try VNImageRequestHandler(cgImage: image).perform([request])
  return request.results?.map(\.boundingBox).max { $0.width * $0.height < $1.width * $1.height }
}

func crop(_ image: CGImage, _ box: CGRect) -> [UInt8] {
  let w = image.width, h = image.height, stride = w * 4
  var px = [UInt8](repeating: 0, count: stride * h)
  let info = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
  px.withUnsafeMutableBytes {
    CGContext(
      data: $0.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: stride,
      space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: info)!
      .draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
  }
  let side = max(box.width * Double(w), box.height * Double(h))
  let left = box.midX * Double(w) - side / 2
  let top = (1 - box.midY) * Double(h) - side / 2
  let cell = side / Double(size)
  let n = max(1, min(4, Int(cell.rounded(.up))))
  var out = [UInt8](repeating: 0, count: size * size)
  for row in 0..<size {
    for col in 0..<size {
      var sum = 0.0
      for sy in 0..<n {
        let y = Int((top + (Double(row) + (Double(sy) + 0.5) / Double(n)) * cell).rounded(.down))
        for sx in 0..<n {
          let x = Int((left + (Double(col) + (Double(sx) + 0.5) / Double(n)) * cell).rounded(.down))
          let i = min(max(y, 0), h - 1) * stride + min(max(x, 0), w - 1) * 4
          sum += 0.114 * Double(px[i]) + 0.587 * Double(px[i + 1]) + 0.299 * Double(px[i + 2])
        }
      }
      out[row * size + col] = UInt8((sum / Double(n * n)).rounded())
    }
  }
  return out
}

func save(_ gray: [UInt8], _ url: URL) {
  let image = CGImage(
    width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: size,
    space: CGColorSpaceCreateDeviceGray(), bitmapInfo: [],
    provider: CGDataProvider(data: Data(gray) as CFData)!, decode: nil,
    shouldInterpolate: false, intent: .defaultIntent)!
  let dest = CGImageDestinationCreateWithURL(
    url as CFURL, UTType.png.identifier as CFString, 1, nil)!
  CGImageDestinationAddImage(dest, image, nil)
  guard CGImageDestinationFinalize(dest) else { fatalError("Cannot write \(url.path)") }
}

let args = CommandLine.arguments
let outDir = URL(fileURLWithPath: args[1])
let count = Int(args[2])!
var saved = 0, missed = 0
for path in args.dropFirst(3) {
  let video = URL(fileURLWithPath: path)
  let asset = AVURLAsset(url: video)
  let seconds = try await asset.load(.duration).seconds
  let generator = AVAssetImageGenerator(asset: asset)
  generator.appliesPreferredTrackTransform = true
  generator.requestedTimeToleranceBefore = .zero
  generator.requestedTimeToleranceAfter = .zero
  // Clips begin and end with a resting face, so sample only the middle 60%.
  for i in 0..<count {
    let t = seconds * (0.2 + 0.6 * (Double(i) + 0.5) / Double(count))
    let image = try await generator.image(at: CMTime(seconds: t, preferredTimescale: 600)).image
    guard let box = try largestFace(image) else { missed += 1; continue }
    let name = video.deletingPathExtension().lastPathComponent + "_\(i).png"
    save(crop(image, box), outDir.appendingPathComponent(name))
    saved += 1
  }
}
print("saved \(saved), no face \(missed)")
