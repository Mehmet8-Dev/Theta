import CoreML
import Darwin
import Dispatch
import Foundation
import Metal

private struct Contract: Decodable {
    let version: Int
    let width: Int
    let layers: [Int]
}

private enum RunnerError: Error {
    case contract(String)
    case truncated
}

private func readExact(_ buffer: UnsafeMutableRawBufferPointer, allowEOF: Bool = false) throws -> Bool {
    var offset = 0
    while offset < buffer.count {
        let count = Darwin.read(STDIN_FILENO, buffer.baseAddress! + offset, buffer.count - offset)
        if count < 0 && errno == EINTR { continue }
        if count == 0 && offset == 0 && allowEOF { return false }
        guard count > 0 else { throw RunnerError.truncated }
        offset += count
    }
    return true
}

private func writeAll(_ buffer: UnsafeRawBufferPointer) throws {
    var offset = 0
    while offset < buffer.count {
        let count = Darwin.write(STDOUT_FILENO, buffer.baseAddress! + offset, buffer.count - offset)
        if count < 0 && errno == EINTR { continue }
        guard count > 0 else {
            throw RunnerError.truncated
        }
        offset += count
    }
}

/// The compiled plan describes preferred placement. This helper does not
/// claim it observed physical ANE execution, which needs a device trace.
@available(macOS 15.0, *)
@main struct ThetaANE {
    static func inventory() throws {
        let metal: [[String: Any]] = MTLCopyAllDevices().map { device in
            let families = (1...11).filter { index in
                MTLGPUFamily(rawValue: 1000 + index).map { device.supportsFamily($0) } ?? false
            }
            var metal4 = false
            var metal4Queue = false
            var metal4Compiler = false
            if #available(macOS 26.0, *) {
                metal4 = device.supportsFamily(.metal4)
                if metal4 {
                    metal4Queue = device.makeMTL4CommandQueue() != nil
                    metal4Compiler = (try? device.makeCompiler(descriptor: MTL4CompilerDescriptor())) != nil
                }
            }
            return ["name": device.name, "apple_families": families, "metal4": metal4,
                    "metal4_queue_available": metal4Queue,
                    "metal4_compiler_available": metal4Compiler,
                    "gpu_neural_accelerator_family": families.contains(10),
                    "unified_memory": device.hasUnifiedMemory,
                    "working_set_bytes": device.recommendedMaxWorkingSetSize,
                    "max_buffer_bytes": device.maxBufferLength]
        }
        let devices = MLModel.availableComputeDevices.map { device -> String in
            switch device {
            case .cpu: return "cpu"
            case .gpu: return "gpu"
            case .neuralEngine: return "ane"
            @unknown default: return "unknown"
            }
        }
        let data = try JSONSerialization.data(withJSONObject: ["metal": metal, "core_ml_devices": devices])
        try FileHandle.standardOutput.write(contentsOf: data)
    }

    static func main() async throws {
        if CommandLine.arguments.dropFirst().elementsEqual(["--inventory"]) {
            return try inventory()
        }
        guard CommandLine.arguments.count == 2 else { throw RunnerError.contract("bundle directory required") }
        let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let contract = try JSONDecoder().decode(
            Contract.self, from: Data(contentsOf: directory.appendingPathComponent("manifest.json")))
        guard [1, 2].contains(contract.version), (1...16384).contains(contract.width), !contract.layers.isEmpty,
              contract.layers.count <= 256, Set(contract.layers).count == contract.layers.count else {
            throw RunnerError.contract("invalid ANE contract")
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        var models: [Int: MLModel] = [:]
        var compiledModels: [URL] = []
        defer {
            for compiled in compiledModels { try? FileManager.default.removeItem(at: compiled) }
        }
        for layer in contract.layers {
            let source = directory.appendingPathComponent("\(layer).mlpackage", isDirectory: true)
            let compiled = try await MLModel.compileModel(at: source)
            compiledModels.append(compiled)
            let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: configuration)
            guard case let .program(program) = plan.modelStructure,
                  let main = program.functions["main"] else {
                throw RunnerError.contract("Core ML program has no main function")
            }
            let projections = main.block.operations.filter {
                ["linear", "matmul", "conv"].contains($0.operatorName)
            }
            guard projections.count >= 3, projections.allSatisfy({ operation in
                if case .neuralEngine? = plan.deviceUsage(for: operation)?.preferred { return true }
                return false
            }) else {
                throw RunnerError.contract("Core ML does not prefer ANE for every FFN projection in layer \(layer)")
            }
            let model = try await MLModel.load(contentsOf: compiled, configuration: configuration)
            for (name, description) in [("hidden", model.modelDescription.inputDescriptionsByName),
                                        ("result", model.modelDescription.outputDescriptionsByName)] {
                guard let array = description[name]?.multiArrayConstraint,
                      array.dataType == .float32, array.shape.map({ $0.intValue }) == [1, contract.width] else {
                    throw RunnerError.contract("invalid Core ML \(name) tensor in layer \(layer)")
                }
            }
            models[layer] = model
        }
        let shape = [NSNumber(value: 1), NSNumber(value: contract.width)]
        let input = try MLMultiArray(shape: shape, dataType: .float32)
        let output = try MLMultiArray(shape: shape, dataType: .float32)
        let options = MLPredictionOptions()
        options.outputBackings = ["result": output]
        let features = try MLDictionaryFeatureProvider(dictionary: ["hidden": input])
        let size = contract.width * MemoryLayout<Float>.size
        let inputBuffer = UnsafeMutableRawBufferPointer(start: input.dataPointer, count: size)
        var header: UInt32 = 0
        var packed = Array(repeating: Float.zero, count: contract.width)
        try FileHandle.standardOutput.write(contentsOf: Data("ANE2".utf8))
        while try withUnsafeMutableBytes(of: &header, { try readExact($0, allowEOF: true) }) {
            let layer = Int(UInt32(littleEndian: header))
            guard let model = models[layer] else {
                throw RunnerError.contract("unexpected ANE layer")
            }
            _ = try readExact(inputBuffer)
            let start = DispatchTime.now().uptimeNanoseconds
            let prediction = try await model.prediction(from: features, options: options)
            let duration = DispatchTime.now().uptimeNanoseconds - start
            guard let result = prediction.featureValue(for: "result")?.multiArrayValue,
                  result.count == contract.width, result.dataType == .float32 else {
                throw RunnerError.contract("invalid ANE output")
            }
            let repack = result.strides.last?.intValue != 1
            if !repack {
                try writeAll(UnsafeRawBufferPointer(start: result.dataPointer, count: size))
            } else {
                for index in packed.indices { packed[index] = result[index].floatValue }
                try packed.withUnsafeBytes { try writeAll($0) }
            }
            var predictionTime = duration.littleEndian
            var repackedBytes = UInt64(repack ? size : 0).littleEndian
            try withUnsafeBytes(of: &predictionTime) { try writeAll($0) }
            try withUnsafeBytes(of: &repackedBytes) { try writeAll($0) }
        }
    }
}
