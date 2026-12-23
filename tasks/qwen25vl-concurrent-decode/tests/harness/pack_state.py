import torch

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
_ELEMSIZE = {"bfloat16": 2, "float16": 2, "float32": 4}


def plan(per_request_layers, rope_offsets, first_tokens, num_layers, kv_heads, head_dim, dtype_name="bfloat16"):
    if dtype_name not in _ELEMSIZE:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    elemsize = _ELEMSIZE[dtype_name]
    requests, offset = [], 0
    for layers, rope_offset, first_token in zip(per_request_layers, rope_offsets, first_tokens):
        if len(layers) != num_layers:
            raise ValueError("every request must supply exactly num_layers (keys, values) pairs")
        seq_len = layers[0][0].shape[2]
        for keys, values in layers:
            if keys.shape != (1, kv_heads, seq_len, head_dim) or values.shape != keys.shape:
                raise ValueError("every layer of one request must share that request's seq_len")
        per_layer_bytes = 2 * kv_heads * seq_len * head_dim * elemsize
        block_bytes = num_layers * per_layer_bytes
        requests.append({"seq_len": seq_len, "rope_offset": int(rope_offset),
                          "first_token": int(first_token), "byte_offset": offset,
                          "per_layer_bytes": per_layer_bytes})
        offset += block_bytes
    header = {"num_layers": num_layers, "kv_heads": kv_heads, "head_dim": head_dim,
              "dtype": dtype_name, "requests": requests, "total_bytes": offset}
    return header, offset


def _layer_view(flat_bytes, byte_offset, per_layer_bytes, layer_idx, kv_heads, seq_len, head_dim, dtype):
    half = per_layer_bytes // 2
    start = byte_offset + layer_idx * per_layer_bytes
    keys_bytes = flat_bytes[start: start + half]
    values_bytes = flat_bytes[start + half: start + per_layer_bytes]
    shape = (1, kv_heads, seq_len, head_dim)
    return keys_bytes.view(dtype).view(shape), values_bytes.view(dtype).view(shape)


def pack(flat_bytes, header, per_request_layers):
    dtype = _DTYPES[header["dtype"]]
    for request, layers in zip(header["requests"], per_request_layers):
        for layer_idx, (keys, values) in enumerate(layers):
            k_view, v_view = _layer_view(flat_bytes, request["byte_offset"], request["per_layer_bytes"],
                                          layer_idx, header["kv_heads"], request["seq_len"],
                                          header["head_dim"], dtype)
            k_view.copy_(keys.to(dtype).reshape(k_view.shape))
            v_view.copy_(values.to(dtype).reshape(v_view.shape))


def unpack(flat_bytes, header):
    dtype = _DTYPES[header["dtype"]]
    states = []
    for request in header["requests"]:
        layers = [_layer_view(flat_bytes, request["byte_offset"], request["per_layer_bytes"],
                               layer_idx, header["kv_heads"], request["seq_len"], header["head_dim"], dtype)
                  for layer_idx in range(header["num_layers"])]
        states.append({"layers": layers, "rope_offset": request["rope_offset"],
                        "first_token": request["first_token"]})
    return states
