#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

API_AVAILABLE(macos(26.0))
@interface ThetaPass : NSObject
@property(strong) id<MTL4MachineLearningPipelineState> pipeline;
@property(strong) id<MTL4ArgumentTable> arguments;
@property(strong) id<MTLHeap> scratch;
@end

@implementation ThetaPass
@end

static int fail(NSString *message, NSError *error) {
    fprintf(stderr, "Theta Metal 4 ML: %s\n", (error ? error.localizedDescription : message).UTF8String);
    return 1;
}

static BOOL bindingShape(id<MTLTensorBinding> binding, NSInteger width) API_AVAILABLE(macos(26.0)) {
    MTLTensorExtents *dimensions = binding.dimensions;
    return binding.tensorDataType == MTLTensorDataTypeFloat32 && dimensions.rank == 2
        && [dimensions extentAtDimensionIndex:0] == width
        && [dimensions extentAtDimensionIndex:1] == 1;
}

// Conversion gives the model one input and one output. Use reflected names to
// identify them even when the compiler decorates the resource indices.
static id<MTLTensorBinding> namedBinding(NSArray<id<MTLBinding>> *bindings, NSString *name)
    API_AVAILABLE(macos(26.0)) {
    id<MTLTensorBinding> match = nil;
    for (id<MTLBinding> entry in bindings) {
        if (entry.type != MTLBindingTypeTensor || ![entry.name.lowercaseString containsString:name]) continue;
        if (match != nil) return nil;
        match = (id<MTLTensorBinding>)entry;
    }
    return match;
}

static int run(NSURL *directory, uint64_t budget) API_AVAILABLE(macos(26.0)) {
    NSError *error = nil;
    NSData *manifest = [NSData dataWithContentsOfURL:[directory URLByAppendingPathComponent:@"manifest.json"]
                                            options:0 error:&error];
    if (!manifest) return fail(@"missing manifest", error);
    id object = [NSJSONSerialization JSONObjectWithData:manifest options:0 error:&error];
    if (![object isKindOfClass:NSDictionary.class]) return fail(@"invalid manifest", error);
    NSDictionary *contract = object;
    NSInteger width = [contract[@"width"] integerValue];
    NSArray *layers = contract[@"layers"];
    uint64_t weights = [contract[@"bytes"] unsignedLongLongValue];
    if (![contract[@"engine"] isEqual:@"metal4"] || [contract[@"version"] intValue] != 2
        || width < 1 || width > 16384 || ![layers isKindOfClass:NSArray.class]
        || layers.count == 0 || layers.count > 256 || weights == 0 || weights > budget) {
        return fail(@"invalid FFN contract", nil);
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (![device supportsFamily:MTLGPUFamilyMetal4]) return fail(@"Metal 4 unavailable", nil);
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> command = [device newCommandBuffer];
    if (!queue || !allocator || !command) return fail(@"could not allocate Metal 4 command objects", nil);
    id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
    if (!compiler) return fail(@"Metal 4 compiler unavailable", error);
    id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                                                   error:&error];
    if (!residency) return fail(@"could not allocate residency set", error);
    const size_t rowBytes = (size_t)width * sizeof(float);
    if (budget - weights < 2 * rowBytes) return fail(@"tensor budget exceeded", nil);
    uint64_t remaining = budget - weights - 2 * rowBytes;
    NSInteger extents[] = {width, 1}, zeros[] = {0, 0}, strides[] = {1, width};
    MTLTensorExtents *shape = [[MTLTensorExtents alloc] initWithRank:2 values:extents];
    MTLTensorExtents *origin = [[MTLTensorExtents alloc] initWithRank:2 values:zeros];
    MTLTensorExtents *rowMajor = [[MTLTensorExtents alloc] initWithRank:2 values:strides];
    MTLTensorDescriptor *tensor = [MTLTensorDescriptor new];
    tensor.dimensions = shape;
    tensor.dataType = MTLTensorDataTypeFloat32;
    tensor.usage = MTLTensorUsageMachineLearning;
    tensor.storageMode = MTLStorageModeShared;
    id<MTLTensor> input = [device newTensorWithDescriptor:tensor error:&error];
    if (!input) return fail(@"could not allocate input tensor", error);
    id<MTLTensor> output = [device newTensorWithDescriptor:tensor error:&error];
    if (!output) return fail(@"could not allocate output tensor", error);
    [residency addAllocation:input];
    [residency addAllocation:output];
    NSMutableDictionary<NSNumber *, ThetaPass *> *passes = [NSMutableDictionary dictionary];
    for (NSNumber *layer in layers) {
        if (![layer isKindOfClass:NSNumber.class] || layer.integerValue < 0 || layer.integerValue > 255
            || passes[layer] != nil) return fail(@"invalid FFN layer", nil);
        NSString *name = [NSString stringWithFormat:@"%ld.mtlpackage", (long)layer.integerValue];
        id<MTLLibrary> library = [device newLibraryWithURL:[directory URLByAppendingPathComponent:name]
                                                   error:&error];
        if (!library) return fail(@"could not load Metal package", error);
        MTLFunctionReflection *entry = [library reflectionForFunctionWithName:@"main"];
        id<MTLTensorBinding> parameter = namedBinding(entry.bindings, @"hidden");
        if (!parameter) return fail(@"missing FFN input binding", nil);
        MTL4LibraryFunctionDescriptor *function = [MTL4LibraryFunctionDescriptor new];
        function.name = @"main";
        function.library = library;
        MTL4MachineLearningPipelineDescriptor *descriptor = [MTL4MachineLearningPipelineDescriptor new];
        descriptor.machineLearningFunctionDescriptor = function;
        descriptor.options = [MTL4PipelineOptions new];
        descriptor.options.shaderReflection = MTL4ShaderReflectionBindingInfo;
        [descriptor setInputDimensions:shape atBufferIndex:parameter.index];
        ThetaPass *pass = [ThetaPass new];
        pass.pipeline = [compiler newMachineLearningPipelineStateWithDescriptor:descriptor error:&error];
        if (!pass.pipeline) return fail(@"could not compile Metal ML pipeline", error);

        NSArray *bindings = pass.pipeline.reflection.bindings;
        id<MTLTensorBinding> source = namedBinding(bindings, @"hidden");
        id<MTLTensorBinding> target = namedBinding(bindings, @"result");
        NSUInteger tensors = 0;
        for (id<MTLBinding> b in bindings) tensors += b.type == MTLBindingTypeTensor;
        NSUInteger count = MAX(source.index, target.index) + 1;
        if (!source || !target || tensors != 2 || source.index == target.index || count == 0 || count > 31
            || !bindingShape(source, width) || !bindingShape(target, width)) {
            return fail(@"unexpected compiled tensor bindings", nil);
        }
        MTL4ArgumentTableDescriptor *table = [MTL4ArgumentTableDescriptor new];
        table.maxBufferBindCount = count;
        pass.arguments = [device newArgumentTableWithDescriptor:table error:&error];
        if (!pass.arguments) return fail(@"could not allocate argument table", error);
        [pass.arguments setResource:input.gpuResourceID atBufferIndex:source.index];
        [pass.arguments setResource:output.gpuResourceID atBufferIndex:target.index];

        MTLHeapDescriptor *heap = [MTLHeapDescriptor new];
        heap.type = MTLHeapTypePlacement;
        heap.size = MAX(pass.pipeline.intermediatesHeapSize, 16384UL);
        if (heap.size > remaining) return fail(@"intermediates heap exceeds stage budget", nil);
        remaining -= heap.size;
        pass.scratch = [device newHeapWithDescriptor:heap];
        if (!pass.scratch) return fail(@"could not allocate intermediates heap", nil);
        [residency addAllocation:pass.scratch];
        passes[@(layer.integerValue)] = pass;
    }
    [residency commit];
    [queue addResidencySet:residency];
    NSMutableData *row = [NSMutableData dataWithLength:rowBytes];
    if (fwrite("MTL4", 1, 4, stdout) != 4 || fflush(stdout)) return 1;
    for (;;) @autoreleasepool {
        uint32_t layer;
        size_t header = fread(&layer, 1, sizeof layer, stdin);
        if (header == 0 && feof(stdin)) return 0;
        ThetaPass *pass = header == sizeof layer ? passes[@(layer)] : nil;
        if (!pass || fread(row.mutableBytes, 1, rowBytes, stdin) != rowBytes) {
            return fail(@"invalid or truncated prediction request", nil);
        }
        [input replaceSliceOrigin:origin sliceDimensions:shape withBytes:row.bytes strides:rowMajor];
        uint64_t started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [command beginCommandBufferWithAllocator:allocator];
        id<MTL4MachineLearningCommandEncoder> encoder = [command machineLearningCommandEncoder];
        if (!encoder) return fail(@"Metal ML encoder unavailable", nil);
        [encoder setPipelineState:pass.pipeline];
        [encoder setArgumentTable:pass.arguments];
        [encoder dispatchNetworkWithIntermediatesHeap:pass.scratch];
        [encoder endEncoding];
        [command endCommandBuffer];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block NSError *failure = nil;
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            failure = feedback.error;
            dispatch_semaphore_signal(done);
        }];
        id<MTL4CommandBuffer> submitted[] = {command};
        [queue commit:submitted count:1 options:options];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 8 * NSEC_PER_SEC))) {
            return fail(@"Metal ML command timed out", nil);
        }
        if (failure) return fail(@"Metal ML command failed", failure);
        uint64_t stats[] = {clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started, 0};
        [allocator reset];
        [output getBytes:row.mutableBytes strides:rowMajor fromSliceOrigin:origin sliceDimensions:shape];
        if (fwrite(row.bytes, 1, rowBytes, stdout) != rowBytes
            || fwrite(stats, 1, sizeof stats, stdout) != sizeof stats || fflush(stdout)) return 1;
    }
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 3) return fail(@"expected bundle path and budget in bytes", nil);
        if (@available(macOS 26.0, *)) {
            return run([NSURL fileURLWithPath:@(argv[1]) isDirectory:YES], strtoull(argv[2], NULL, 10));
        }
        return fail(@"macOS 26 or later required", nil);
    }
}
