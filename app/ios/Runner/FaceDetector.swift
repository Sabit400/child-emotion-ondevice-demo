import CoreVideo
import Flutter
import Vision

/// Finds the largest face in a BGRA frame with Apple's on-device Vision framework.
/// The frame is held in memory only.
final class FaceDetector: NSObject {
  private static var shared: FaceDetector?
  private let queue = DispatchQueue(label: "face-detector", qos: .userInitiated)

  static func register(with messenger: FlutterBinaryMessenger) {
    let detector = FaceDetector()
    shared = detector
    FlutterMethodChannel(
      name: "child_emotion_demo/face_detector", binaryMessenger: messenger
    ).setMethodCallHandler { call, result in
      guard call.method == "detect" else { return result(FlutterMethodNotImplemented) }
      detector.queue.async {
        let reply = detector.detect(call.arguments)
        DispatchQueue.main.async { result(reply) }
      }
    }
  }

  /// Returns [left, top, width, height] (0-1, top-left origin), nil, or FlutterError.
  private func detect(_ arguments: Any?) -> Any? {
    guard let args = arguments as? [String: Any],
      let bytes = (args["bytes"] as? FlutterStandardTypedData)?.data,
      let width = args["width"] as? Int, let height = args["height"] as? Int,
      let bytesPerRow = args["bytesPerRow"] as? Int,
      width > 0, height > 0, bytesPerRow >= width * 4,
      bytes.count >= bytesPerRow * (height - 1) + width * 4
    else { return FlutterError(code: "bad_frame", message: "Invalid frame", details: nil) }

    var created: CVPixelBuffer?
    CVPixelBufferCreate(
      nil, width, height, kCVPixelFormatType_32BGRA,
      [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &created)
    guard let buffer = created else {
      return FlutterError(code: "buffer", message: "Could not allocate frame", details: nil)
    }
    CVPixelBufferLockBaseAddress(buffer, [])
    if let target = CVPixelBufferGetBaseAddress(buffer) {
      let targetStride = CVPixelBufferGetBytesPerRow(buffer)
      bytes.withUnsafeBytes { source in
        for row in 0..<height {
          memcpy(target + row * targetStride, source.baseAddress! + row * bytesPerRow, width * 4)
        }
      }
    }
    CVPixelBufferUnlockBaseAddress(buffer, [])

    let request = VNDetectFaceRectanglesRequest()
    #if targetEnvironment(simulator)
      // The Simulator has no Neural Engine; Vision fails there unless told to use the CPU.
      if #available(iOS 17.0, *),
        let stages = try? request.supportedComputeStageDevices
      {
        for (stage, devices) in stages {
          let cpu = devices.first { if case .cpu = $0 { return true } else { return false } }
          request.setComputeDevice(cpu, for: stage)
        }
      }
    #endif
    do {
      try VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .up).perform([request])
    } catch {
      return FlutterError(code: "vision", message: error.localizedDescription, details: nil)
    }
    let largest = request.results?.max {
      $0.boundingBox.width * $0.boundingBox.height < $1.boundingBox.width * $1.boundingBox.height
    }
    guard let box = largest?.boundingBox else { return nil }
    return [Double(box.minX), Double(1 - box.maxY), Double(box.width), Double(box.height)]
  }
}
