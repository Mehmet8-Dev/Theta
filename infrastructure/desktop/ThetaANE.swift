import CoreML
import Darwin
import Dispatch
import Foundation
import Metal

private struct Contract: Decodable {
    let version: Int
    let width: Int
    let layers: [Int]
    let context: Int?
    let state_sequences: Int?
    let kv_width: Int?
}

@available(macOS 15.0, *)
private struct SequenceLayer {
    let state: MLState
    let nextPosition: UInt32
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
        guard [1, 2, 3].contains(contract.version), (1...16384).contains(contract.width), !contract.layers.isEmpty,
              contract.layers.allSatisfy({ (0..<256).contains($0) }),
              contract.layers.count <= 256, Set(contract.layers).count == contract.layers.count else {
            throw RunnerError.contract("invalid ANE contract")
        }
        let stateful = contract.version == 3
        let context = contract.context ?? 0
        let sequences = contract.state_sequences ?? 0
        if stateful {
            guard (1...8192).contains(context), (1...32).contains(sequences),
                  (1...contract.width).contains(contract.kv_width ?? 0) else {
                throw RunnerError.contract("invalid Core ML state dimensions")
            }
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
            guard projections.count >= (stateful ? 7 : 3), projections.allSatisfy({ operation in
                if case .neuralEngine? = plan.deviceUsage(for: operation)?.preferred { return true }
                return false
            }) else {
                throw RunnerError.contract("Core ML does not prefer ANE for every selected projection in layer \(layer)")
            }
            let model = try await MLModel.load(contentsOf: compiled, configuration: configuration)
            for (name, description) in [("hidden", model.modelDescription.inputDescriptionsByName),
                                        ("result", model.modelDescription.outputDescriptionsByName)] {
                guard let array = description[name]?.multiArrayConstraint,
                      array.dataType == .float32, array.shape.map({ $0.intValue }) == [1, contract.width] else {
                    throw RunnerError.contract("invalid Core ML \(name) tensor in layer \(layer)")
                }
            }
            if stateful {
                guard let position = model.modelDescription.inputDescriptionsByName["position"]?.multiArrayConstraint,
                      position.dataType == .int32, position.shape.map({ $0.intValue }) == [1],
                      Set(model.modelDescription.stateDescriptionsByName.keys) == Set(["keys", "values"]) else {
                    throw RunnerError.contract("invalid Core ML position input or KV state")
                }
                for description in model.modelDescription.stateDescriptionsByName.values {
                    guard let state = description.stateConstraint, state.dataType == .float16,
                          state.bufferShape.count == 3, state.bufferShape[1] == context,
                          state.bufferShape[0] * state.bufferShape[2] == contract.kv_width else {
                        throw RunnerError.contract("invalid Core ML KV buffer geometry")
                    }
                }
            }
            models[layer] = model
        }
        let shape = [NSNumber(value: 1), NSNumber(value: contract.width)]
        let input = try MLMultiArray(shape: shape, dataType: .float32)
        let output = try MLMultiArray(shape: shape, dataType: .float32)
        let options = MLPredictionOptions()
        options.outputBackings = ["result": output]
        let position = try MLMultiArray(shape: [1], dataType: .int32)
        let inputs = stateful ? ["hidden": input, "position": position] : ["hidden": input]
        let features = try MLDictionaryFeatureProvider(dictionary: inputs)
        var states: [Int: SequenceLayer] = [:]
        let size = contract.width * MemoryLayout<Float>.size
        let inputBuffer = UnsafeMutableRawBufferPointer(start: input.dataPointer, count: size)
        var header: UInt32 = 0
        var packed = Array(repeating: Float.zero, count: contract.width)
        try FileHandle.standardOutput.write(contentsOf: Data((stateful ? "ANE3" : "ANE2").utf8))
        while try withUnsafeMutableBytes(of: &header, { try readExact($0, allowEOF: true) }) {
            let layer = Int(UInt32(littleEndian: header))
            if stateful && layer == Int(UInt32.max) {
                var rawSequence: UInt32 = 0
                _ = try withUnsafeMutableBytes(of: &rawSequence) { try readExact($0) }
                let sequence = Int(UInt32(littleEndian: rawSequence))
                guard sequence < sequences else { throw RunnerError.contract("invalid state release") }
                for layer in contract.layers {
                    states.removeValue(forKey: sequence * 256 + layer)
                }
                try FileHandle.standardOutput.write(contentsOf: Data("FREE".utf8))
                continue
            }
            guard let model = models[layer] else {
                throw RunnerError.contract("unexpected ANE layer")
            }
            var coordinate: (Int, UInt32)?
            if stateful {
                var fields = [UInt32](repeating: 0, count: 2)
                _ = try fields.withUnsafeMutableBytes { try readExact($0) }
                let sequence = Int(UInt32(littleEndian: fields[0]))
                let pos = UInt32(littleEndian: fields[1])
                guard sequence < sequences, Int(pos) < context else {
                    throw RunnerError.contract("invalid Core ML state cursor")
                }
                coordinate = (sequence * 256 + layer, pos)
            }
            _ = try readExact(inputBuffer)
            let start = DispatchTime.now().uptimeNanoseconds
            let prediction: any MLFeatureProvider
            if let (key, pos) = coordinate {
                let current: SequenceLayer
                if let existing = states[key] {
                    current = existing
                } else {
                    guard pos == 0 else { throw RunnerError.contract("Core ML state must start at position zero") }
                    current = SequenceLayer(state: model.makeState(), nextPosition: 0)
                }
                guard pos == current.nextPosition else {
                    throw RunnerError.contract("out-of-order Core ML state update")
                }
                position[0] = NSNumber(value: pos)
                // The pipe loop awaits completion before reusing input, output or state.
                prediction = try await model.prediction(from: features, using: current.state, options: options)
                states[key] = SequenceLayer(state: current.state, nextPosition: pos + 1)
            } else {
                prediction = try await model.prediction(from: features, options: options)
            }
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
