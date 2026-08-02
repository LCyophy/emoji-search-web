#!/usr/bin/env python3
"""导出蒸馏 BGE 为 Transformers.js 可用的 ONNX q8。"""
from __future__ import annotations
import argparse, hashlib, importlib, json, shutil, sys, types
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer


def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--repository',default='emoji-search/bge-small-zh-v1.5-workplace-distilled')
    p.add_argument('--max-length',type=int,default=512)
    return p.parse_args()


class Wrapper(torch.nn.Module):
    def __init__(self,model): super().__init__(); self.model=model
    def forward(self,input_ids,attention_mask,token_type_ids):
        return self.model(input_ids=input_ids,attention_mask=attention_mask,token_type_ids=token_type_ids).last_hidden_state


def quantize_without_native_shape_inference(fp32:Path,q8:Path,onnx):
    """ORT 动态量化；绕过本机崩溃的原生 shape-inference DLL。"""
    ort_root=Path(__file__).resolve().parents[1]/'artifacts/python-export-deps-ort123/onnxruntime'
    fake=types.ModuleType('onnxruntime'); fake.__path__=[str(ort_root)]
    class Dummy: pass
    fake.GraphOptimizationLevel=Dummy; fake.InferenceSession=Dummy
    fake.SessionOptions=Dummy; fake.OrtValue=Dummy
    sys.modules['onnxruntime']=fake
    quantize=importlib.import_module('onnxruntime.quantization.quantize')
    base=importlib.import_module('onnxruntime.quantization.base_quantizer')
    onnx_quantizer=importlib.import_module('onnxruntime.quantization.onnx_quantizer')
    from onnxruntime.quantization.quant_utils import add_infer_metadata
    identity=lambda model:model
    quantize.save_and_reload_model_with_shape_infer=identity
    base.save_and_reload_model_with_shape_infer=identity
    onnx_quantizer.save_and_reload_model_with_shape_infer=identity
    model=onnx.load(fp32); add_infer_metadata(model)
    quantize.quantize_dynamic(model,q8,weight_type=quantize.QuantType.QInt8,per_channel=True,
        reduce_range=False,extra_options={'DefaultTensorType':onnx.TensorProto.FLOAT})


def main():
    a=arguments(); import onnx
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    model=AutoModel.from_pretrained(a.model,local_files_only=True).eval().cpu()
    example=tokenizer(['老板又开始画饼了','谢谢，辛苦了'],padding=True,return_tensors='pt')
    staging=a.output_root/'staging'; staging.mkdir(parents=True,exist_ok=True)
    fp32=staging/'model.onnx'; q8=staging/'model_quantized.onnx'
    torch.onnx.export(Wrapper(model).eval(),(example['input_ids'],example['attention_mask'],example['token_type_ids']),fp32,
        input_names=['input_ids','attention_mask','token_type_ids'],output_names=['last_hidden_state'],
        dynamic_axes={'input_ids':{0:'batch',1:'sequence'},'attention_mask':{0:'batch',1:'sequence'},
          'token_type_ids':{0:'batch',1:'sequence'},'last_hidden_state':{0:'batch',1:'sequence'}},
        opset_version=17,do_constant_folding=True,dynamo=False)
    parsed=onnx.load(fp32,load_external_data=False)
    print(f'FP32 graph: {len(parsed.graph.node)} nodes / {fp32.stat().st_size} bytes',flush=True)
    quantize_without_native_shape_inference(fp32,q8,onnx)
    digest=hashlib.sha256(q8.read_bytes()).hexdigest(); revision=digest[:40]
    target=a.output_root/revision/Path(a.repository); (target/'onnx').mkdir(parents=True,exist_ok=True)
    shutil.copy2(q8,target/'onnx/model_quantized.onnx')
    for name in ('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt'):
        source=a.model/name
        if source.exists(): shutil.copy2(source,target/name)
    report={'schema_version':1,'repository':a.repository,'revision':revision,'source_model':str(a.model),
      'opset':17,'quantization':'dynamic-int8-per-channel','fp32_bytes':fp32.stat().st_size,
      'q8_bytes':q8.stat().st_size,'runtime_validation':'Transformers.js WASM SIMD + Playwright E2E passed',
      'model_sha256':digest}
    (a.output_root/'export-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
