"""Verify native precision and export the RGB behavior head as a standalone engine."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch

from aihub_phase6_baseline import save
from aihub_vision_behavior import model_for


def timed(function,warmup=12,repetitions=60):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    out=[]
    for _ in range(repetitions):
        begin=perf_counter()
        function()
        torch.cuda.synchronize()
        out.append((perf_counter()-begin)*1000)
    return np.quantile(out,[.5,.95,.99])


def run(results,output):
    output.mkdir(parents=True,exist_ok=True)
    source=results/"extension/comparison/behavior/E_rgb_42"
    cfg=json.loads((source/"completed.json").read_text())["spec"]["cfg"]
    state=torch.load(source/"weights.pt",weights_only=True,map_location="cpu")
    net=model_for(512,6,cfg).eval()
    net.load_state_dict(state)
    x=torch.randn(32,512,generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        exact=net(x).numpy()
    path=output/"rgb_behavior_head.onnx"
    torch.onnx.export(net,x[:1],path,input_names=["standardized_resnet18_features"],
                      output_names=["logits"],dynamic_axes={"standardized_resnet18_features":{0:"batch"},
                                                             "logits":{0:"batch"}},opset_version=17,dynamo=False)
    model=onnx.load(path)
    onnx.checker.check_model(model)
    session=ReferenceEvaluator(model)
    output_onnx=session.run(None,{session.input_names[0]:x.numpy()})[0]
    rows=[dict(mode="onnx_reference_cpu",batch=32,max_abs=float(np.abs(output_onnx-exact).max()),
               decision_agreement=float((output_onnx.argmax(1)==exact.argmax(1)).mean()))]
    if not np.allclose(output_onnx,exact,atol=2e-4,rtol=2e-4):
        raise ValueError("ONNX parity failed")
    net=net.cuda()
    x=x.cuda()
    for name,dtype in (("fp32",None),("fp16",torch.float16),("bf16",torch.bfloat16)):
        if dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():
            continue
        for size in (1,32):
            @torch.inference_mode()
            def run_head():
                with torch.autocast("cuda",enabled=dtype is not None,dtype=dtype):
                    return net(x[:size])
            guess=run_head().float().cpu().numpy()
            p50,p95,p99=timed(run_head)
            rows.append(dict(mode=name,batch=size,max_abs=float(np.abs(guess-exact[:size]).max()),
                             decision_agreement=float((guess.argmax(1)==exact[:size].argmax(1)).mean()),
                             p50_ms=p50,p95_ms=p95,p99_ms=p99))
    try:
        import tensorrt as trt
        logger=trt.Logger(trt.Logger.ERROR)
        builder=trt.Builder(logger)
        network=builder.create_network(0)
        parser=trt.OnnxParser(network,logger)
        if not parser.parse(path.read_bytes()):
            raise RuntimeError(str([parser.get_error(i) for i in range(parser.num_errors)]))
        config=builder.create_builder_config()
        profile=builder.create_optimization_profile()
        input_name=network.get_input(0).name
        profile.set_shape(input_name,(1,512),(16,512),(64,512))
        config.add_optimization_profile(profile)
        serialized=builder.build_serialized_network(network,config)
        if serialized is None:
            raise RuntimeError("TensorRT builder returned no engine")
        engine_bytes=bytes(serialized)
        (output/"rgb_behavior_head.engine").write_bytes(engine_bytes)
        runtime=trt.Runtime(logger)
        engine=runtime.deserialize_cuda_engine(engine_bytes)
        context=engine.create_execution_context()
        stream=torch.cuda.current_stream()
        for size in (1,32):
            context.set_input_shape(input_name,(size,512))
            y=torch.empty((size,6),device="cuda",dtype=torch.float32)
            context.set_tensor_address(input_name,x.data_ptr())
            context.set_tensor_address("logits",y.data_ptr())
            def run_engine():
                if not context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError("TensorRT inference failed")
            run_engine()
            torch.cuda.synchronize()
            guess=y.cpu().numpy()
            p50,p95,p99=timed(run_engine)
            rows.append(dict(mode="tensorrt_fp32",batch=size,max_abs=float(np.abs(guess-exact[:size]).max()),
                             decision_agreement=float((guess.argmax(1)==exact[:size].argmax(1)).mean()),
                             p50_ms=p50,p95_ms=p95,p99_ms=p99))
    except (ImportError,RuntimeError,AttributeError,TypeError,OSError) as exc:
        (output/"tensorrt_error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        print(exc,flush=True)
    save(rows,output,"export")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
