import CoreML
import Foundation

private struct Contract: Decodable {
    let version: Int
    let width: Int
    let layers: [Int]
}

private enum RunnerError: Error {
    case contract(String)
    case truncated
}

private func exact(_ count: Int, allowEOF: Bool = false) throws -> Data? {
    var result = Data()
    result.reserveCapacity(count)
    while result.count < count {
        guard let part = try FileHandle.standardInput.read(upToCount: count - result.count),
              !part.isEmpty else {
            if allowEOF && result.isEmpty { return nil }
            throw RunnerError.truncated
        }
        result.append(part)
    }
    return result
}

/// The compiled plan describes preferred placement. This helper does not
/// claim it observed physical ANE execution, which needs a device trace.
@available(macOS 15.0, *)
@main struct ThetaANE {
    static func main() async throws {
        guard CommandLine.arguments.count == 2 else { throw RunnerError.contract("bundle directory required") }
        let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let contract = try JSONDecoder().decode(
            Contract.self, from: Data(contentsOf: directory.appendingPathComponent("manifest.json")))
        guard contract.version == 1, (1...16384).contains(contract.width), !contract.layers.isEmpty,
              contract.layers.count <= 256, Set(contract.layers).count == contract.layers.count else {
            throw RunnerError.contract("invalid ANE contract")
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        var models: [Int: MLModel] = [:]
        for layer in contract.layers {
            let source = directory.appendingPathComponent("\(layer).mlpackage", isDirectory: true)
            let compiled = try await MLModel.compileModel(at: source)
            let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: configuration)
            guard case let .program(program) = plan.modelStructure,
                  let main = program.functions["main"] else {
                throw RunnerError.contract("Core ML program has no main function")
            }
            let projections = main.block.operations.filter {
                ["linear", "matmul", "conv"].contains($0.operatorName)
            }
            guard projections.count >= 3, projections.allSatisfy({
                plan.deviceUsage(for: $0)?.preferred is MLNeuralEngineComputeDevice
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
        let features = try MLDictionaryFeatureProvider(dictionary: ["hidden": input])
        try FileHandle.standardOutput.write(contentsOf: Data("ANE1".utf8))
        while let header = try exact(4, allowEOF: true) {
            let layer = header.enumerated().reduce(0) { $0 | (Int($1.element) << ($1.offset * 8)) }
            guard let model = models[layer], let data = try exact(contract.width * 4) else {
                throw RunnerError.contract("unexpected ANE layer")
            }
            _ = data.copyBytes(to: input.dataPointer.assumingMemoryBound(to: UInt8.self), count: data.count)
            let prediction = try model.prediction(from: features)
            guard let result = prediction.featureValue(for: "result")?.multiArrayValue,
                  result.count == contract.width, result.dataType == .float32 else {
                throw RunnerError.contract("invalid ANE output")
            }
            let output: Data
            if result.strides.last?.intValue == 1 {
                output = Data(bytes: result.dataPointer, count: contract.width * 4)
            } else {
                let values = (0..<contract.width).map { result[$0].floatValue }
                output = values.withUnsafeBytes { Data($0) }
            }
            try FileHandle.standardOutput.write(contentsOf: output)
        }
    }
}
