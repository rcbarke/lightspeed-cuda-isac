"""One causal temporal encoder with a presence head: the model entry gru (implementation index I-14, selector causal_encoders).

A lean pass of Sprint 6.5 for hypothesis H3. The model reads a history: the opportunities of one
window of the cuSense-like chain, the uplink slots of one TDD period, in the order of the ring.
For each opportunity it is given the frame that the front end of Sprint 3.5 forms for it, one
real value per antenna and position with the invalid elements set to zero, and beside it the
conditioning input of ocudu_cuda_isac.sensing.conditioning: one mask value per position and a few
scalars. Under the entry none of the axis conditioning those two tensors are zero, and the model
is the same model.

  frame     the frame of one opportunity with its mask as one channel more: Conv1d(A + 1 -> c0,
            kernel 7), BatchNorm, ReLU, MaxPool(2), three plain blocks without a residual
            connection as the reference entry cusense_cnn has them, AdaptiveAvgPool1d(1), and
            Linear, ReLU to the features of a frame. Any number of positions gives one vector
  history   one GRU cell, unrolled over the opportunities of the history in their order, on the
            features of a frame joined to the scalars of its conditioning input. The state starts
            at zero with every history and never crosses one: a slot of the window without a
            record leaves the state as it is
  presence  Linear to one logit, on the state behind the last opportunity

The head starts at zero, so an untrained model gives the logit 0 and the loss of a fit starts at
ln 2. The one loss is the binary cross-entropy of the presence logit, in nats, on every history.
The entry has no location head: the heads beyond presence stay with the twin.

The model uses convolutions, a GRU cell and plain linear layers, and no batched product with
broadcast operands. This module reads NumPy and PyTorch and nothing of a host, a simulator or an
episode. Both libraries, the reference entry cusense_cnn, which is written in them, and the ONNX
package are imported by the functions that use them, and the class of the network is made when
a model is first built: the module imports on a host without NumPy and on one without PyTorch,
as every module of the package outside the reference chains does. Such a host reads the name of
the entry, its heads and its declared budget, and builds no model.
"""

import hashlib
import json

ENTRY = "gru"
CONFIG_FIELDS = ("entry", "antennas", "history", "context", "stem_channels", "stem_kernel", "block_channels",
                 "block_kernel", "frame_features", "hidden", "dropout", "heads")
HEADS = ("presence",)
LOSSES = {"presence": {"entry": "bce_logit", "unit": "nats per history", "eligible": "every history",
                       "does": "binary cross-entropy of the presence logit against the label"}}
# The budget that the study of I-14 declares: the plain blocks of the reference entry at a quarter of its widths.
DECLARED = {"stem_channels": 32, "stem_kernel": 7, "block_channels": [32, 64, 64], "block_kernel": 3,
            "frame_features": 64, "hidden": 64, "dropout": 0.1}
SETTINGS = tuple(DECLARED)
FRAMES, MASK, CONTEXT, PRESENT, LOGIT = "frames", "mask", "context", "present", "presence_logit"
OPSET, IR_VERSION = 17, 9
BATCH_NORM_EPSILON = 1e-5  # the default of torch.nn.BatchNorm1d



# ---------------------------------------------------------------- the weight file: that of the reference entry
def pack(model):
    """The bytes of a weight file and its layout: cusense_cnn.pack, the one format of the package."""
    from . import cusense_cnn

    return cusense_cnn.pack(model)


def unpack(model, data, layout):
    """Load a weight file into a model: cusense_cnn.unpack."""
    from . import cusense_cnn

    return cusense_cnn.unpack(model, data, layout)


def tensors_of(model):
    """The tensors of a model that its arithmetic reads, by name: cusense_cnn.tensors_of."""
    from . import cusense_cnn

    return cusense_cnn.tensors_of(model)


def parameters_of(model):
    """How many trained values a model holds: cusense_cnn.parameters_of."""
    from . import cusense_cnn

    return cusense_cnn.parameters_of(model)


# ---------------------------------------------------------------- the configuration
def _count(value, name, low, high):
    from .cusense_cnn import ModelError

    if type(value) is not int or not low <= value <= high:
        raise ModelError(f"{name} must be an integer from {low} to {high}")
    return value


def check_config(config):
    """Check the configuration of one gru model and return it."""
    from .cusense_cnn import ModelError

    if not isinstance(config, dict) or set(config) != set(CONFIG_FIELDS):
        raise ModelError(f"a {ENTRY} configuration requires exactly {', '.join(CONFIG_FIELDS)}")
    if config["entry"] != ENTRY:
        raise ModelError(f"unknown model entry {config['entry']!r}: this module defines {ENTRY}")
    _count(config["antennas"], "antennas", 1, 64)
    _count(config["history"], "history", 1, 64)
    _count(config["context"], "context", 1, 256)
    _count(config["stem_channels"], "stem_channels", 1, 4096)
    for name in ("stem_kernel", "block_kernel"):
        if _count(config[name], name, 1, 63) % 2 == 0:
            raise ModelError(f"{name} must be odd, so that a convolution keeps the centre of its window")
    blocks = config["block_channels"]
    if not isinstance(blocks, list) or len(blocks) != 3:
        raise ModelError("block_channels must list the width of the three plain blocks")
    for value in blocks + [config["frame_features"], config["hidden"]]:
        _count(value, "a width", 1, 8192)
    if type(config["dropout"]) not in (int, float) or not 0 <= config["dropout"] < 1:
        raise ModelError("dropout must be a rate from 0 to below 1")
    if config["heads"] != list(HEADS):
        raise ModelError(f"the entry {ENTRY} has the head presence alone: the heads beyond it stay with the twin")
    return config


def declared_config(antennas, history, context, settings=None):
    """The configuration of a model from the settings of a budget, for an array, a history and a conditioning input."""
    from .cusense_cnn import ModelError

    chosen = json.loads(json.dumps(DECLARED if settings is None else settings))
    if set(chosen) != set(SETTINGS):
        raise ModelError(f"the settings of a {ENTRY} model are exactly {', '.join(SETTINGS)}")
    return check_config(dict(chosen, entry=ENTRY, antennas=antennas, history=history, context=context, heads=list(HEADS)))


def config_sha256(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


# ---------------------------------------------------------------- the network
_NETWORK = []  # the class of the network, once a model was built


def _network():
    """The class of the model: a module of PyTorch, made when a model is first built and then kept.

    A class that is written at the top of this file needs PyTorch when the file is read. Made
    here, it leaves the file to a host that holds none, and it is one class for every model of
    an interpreter.
    """
    if not _NETWORK:
        import torch
        from torch import nn

        from .cusense_cnn import ModelError

        def _block(inputs, outputs, kernel):
            pad = kernel // 2
            return nn.Sequential(nn.Conv1d(inputs, outputs, kernel, stride=2, padding=pad, bias=False),
                                 nn.BatchNorm1d(outputs), nn.ReLU(inplace=True),
                                 nn.Conv1d(outputs, outputs, kernel, stride=1, padding=pad, bias=False),
                                 nn.BatchNorm1d(outputs), nn.ReLU(inplace=True))

        class CausalGRU(nn.Module):
            """One gru model. forward takes the tensors of a batch of histories and returns the presence logits [B]."""

            def __init__(self, config):
                super().__init__()
                self.config = check_config(config)
                stem, kernel, widths = config["stem_channels"], config["stem_kernel"], config["block_channels"]
                self.antennas, self.history, self.context = config["antennas"], config["history"], config["context"]
                self.features, self.hidden = config["frame_features"], config["hidden"]
                self.stem = nn.Sequential(nn.Conv1d(self.antennas + 1, stem, kernel, padding=kernel // 2, bias=False),
                                          nn.BatchNorm1d(stem), nn.ReLU(inplace=True), nn.MaxPool1d(2))
                self.blocks = nn.Sequential(_block(stem, widths[0], config["block_kernel"]),
                                            _block(widths[0], widths[1], config["block_kernel"]),
                                            _block(widths[1], widths[2], config["block_kernel"]))
                self.pool = nn.AdaptiveAvgPool1d(1)
                self.project = nn.Sequential(nn.Linear(widths[2], self.features), nn.ReLU(inplace=True))
                self.cell = nn.GRUCell(self.features + self.context, self.hidden)
                self.drop = nn.Dropout(config["dropout"])
                self.presence = nn.Linear(self.hidden, 1)
                # An untrained model answers with the logit 0.
                nn.init.zeros_(self.presence.weight)
                nn.init.zeros_(self.presence.bias)

            def check(self, frames, mask, context, present):
                if frames.dim() != 4 or frames.shape[1] != self.history or frames.shape[2] != self.antennas:
                    raise ModelError(f"the model takes frames [batch, {self.history}, {self.antennas}, positions], and this "
                                     f"input has the shape {list(frames.shape)}")
                batch, positions = frames.shape[0], frames.shape[3]
                if positions < 16:
                    raise ModelError(f"the model needs 16 positions or more, and this input has {positions}")
                if list(mask.shape) != [batch, self.history, positions] \
                        or list(context.shape) != [batch, self.history, self.context] \
                        or list(present.shape) != [batch, self.history]:
                    raise ModelError(f"the model takes a mask [batch, {self.history}, positions], a context [batch, "
                                     f"{self.history}, {self.context}] and the marks of the opportunities [batch, "
                                     f"{self.history}], and was given {list(mask.shape)}, {list(context.shape)} and "
                                     f"{list(present.shape)}")

            def encode(self, images):
                """The features of some frames: [N, A + 1, K] to [N, features]."""
                return self.project(self.pool(self.blocks(self.stem(images))).flatten(1))

            def forward(self, frames, mask, context, present):
                """The presence logit of each history.

                frames is [B, T, A, K], mask [B, T, K], context [B, T, C] and present [B, T]: 1 where the
                history holds a record at that place, 0 behind its last record. A place without a record
                is not encoded, and it leaves the state as it is.
                """
                self.check(frames, mask, context, present)
                batch, steps, positions = frames.shape[0], frames.shape[1], frames.shape[3]
                images = torch.cat((frames, mask.unsqueeze(2)), dim=2).reshape(batch * steps, self.antennas + 1, positions)
                held = present.reshape(batch * steps) > 0
                encoded = images.new_zeros((batch * steps, self.features))
                if bool(held.any()):
                    encoded[held] = self.encode(images[held])
                encoded = encoded.reshape(batch, steps, self.features)
                state = frames.new_zeros((batch, self.hidden))
                for step in range(steps):
                    keep = (present[:, step] > 0).to(state.dtype).reshape(batch, 1)
                    moved = self.cell(torch.cat((encoded[:, step], context[:, step]), dim=1), state)
                    state = keep * moved + (1.0 - keep) * state
                return self.presence(self.drop(state)).reshape(-1)

        _NETWORK.append(CausalGRU)
    return _NETWORK[0]


def CausalGRU(config):
    """One gru model of a configuration. Its forward takes the tensors of a batch of histories and returns the logits [B]."""
    return _network()(config)


def presence_loss(logits, labels):
    """The loss of one batch: the mean binary cross-entropy of the presence logit, in nats."""
    from torch import nn

    return nn.functional.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))


# ---------------------------------------------------------------- export
def onnx_model(config, data, layout, positions, name="gru"):
    """A frozen model as an ONNX ModelProto, built node by node from its weights, for one history of fixed length.

    The graph takes frames [1, T, A, K], mask [1, T, K], context [1, T, C] and present [1, T] as
    float32 and gives presence_logit [1]. It holds the arithmetic of CausalGRU in evaluation
    mode: the convolutions as convolutions of height one, the batch normalization with the
    epsilon of torch.nn.BatchNorm1d, the GRU cell as its gates, and no dropout. Every place of
    the history is encoded, and the mark of a place decides whether its state is kept.
    """
    import numpy as np

    from .cusense_cnn import ModelError

    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as error:
        raise ModelError(f"the export needs the onnx package in this interpreter: {error}") from None
    config = check_config(config)
    values = np.frombuffer(data, dtype="<f4")
    weights = {item["name"]: values[item["offset"]:item["offset"] + item["count"]].reshape(item["shape"]) for item in layout}
    steps, antennas, context, hidden = config["history"], config["antennas"], config["context"], config["hidden"]
    nodes, initializers, named = [], [], set()

    def constant(label, held):
        if label not in named:
            named.add(label)
            initializers.append(numpy_helper.from_array(np.ascontiguousarray(held), label))
        return label

    def tensor(label):
        if label not in weights:
            raise ModelError(f"the weight file names no tensor {label}: another architecture wrote it")
        return weights[label]

    def node(kind, inputs, outputs, **attributes):
        nodes.append(helper.make_node(kind, inputs, outputs, name=outputs[0], **attributes))
        return outputs[0]

    def convolution(source, label, norm, stride):
        kernel = tensor(f"{label}.weight")
        pad = kernel.shape[2] // 2
        made = node("Conv", [source, constant(f"{label}.weight", kernel.reshape(kernel.shape[0], kernel.shape[1], 1, -1))],
                    [f"{label}.out"], kernel_shape=[1, kernel.shape[2]], strides=[1, stride], pads=[0, pad, 0, pad])
        made = node("BatchNormalization",
                    [made] + [constant(f"{norm}.{part}", tensor(f"{norm}.{part}"))
                              for part in ("weight", "bias", "running_mean", "running_var")],
                    [f"{norm}.out"], epsilon=BATCH_NORM_EPSILON)
        return node("Relu", [made], [f"{norm}.relu"])

    def dense(source, weight, bias, output):
        return node("Gemm", [source, constant(weight, tensor(weight)), constant(bias, tensor(bias))], [output], transB=1)

    # The frame of every place with its mask as one channel more, as images of height one: [T, A + 1, 1, K].
    node("Unsqueeze", [MASK, constant("axis_channel", np.array([2], dtype=np.int64))], ["mask.channel"])
    node("Concat", [FRAMES, "mask.channel"], ["joined"], axis=2)
    last = node("Reshape", ["joined", constant("image_shape", np.array([steps, antennas + 1, 1, positions], dtype=np.int64))],
                ["images"])
    last = convolution(last, "stem.0", "stem.1", 1)
    last = node("MaxPool", [last], ["stem.pool"], kernel_shape=[1, 2], strides=[1, 2])
    for block in range(3):
        last = convolution(last, f"blocks.{block}.0", f"blocks.{block}.1", 2)
        last = convolution(last, f"blocks.{block}.3", f"blocks.{block}.4", 1)
    last = node("GlobalAveragePool", [last], ["pooled"])
    last = node("Flatten", [last], ["pooled.flat"], axis=1)
    last = node("Relu", [dense(last, "project.0.weight", "project.0.bias", "project.out")], ["encoded"])
    node("Reshape", [CONTEXT, constant("context_shape", np.array([steps, context], dtype=np.int64))], ["context.rows"])
    node("Concat", ["encoded", "context.rows"], ["inputs"], axis=1)
    node("Split", ["inputs"], [f"input.{step}" for step in range(steps)], axis=0)
    node("Split", [PRESENT], [f"present.{step}" for step in range(steps)], axis=1)
    constant("one", np.array([1.0], dtype=np.float32))
    constant("half", np.array([0.5], dtype=np.float32))
    state = constant("state.start", np.zeros((1, hidden), dtype=np.float32))
    for step in range(steps):
        dense(f"input.{step}", "cell.weight_ih", "cell.bias_ih", f"gates.i.{step}")
        dense(state, "cell.weight_hh", "cell.bias_hh", f"gates.h.{step}")
        node("Split", [f"gates.i.{step}"], [f"i.r.{step}", f"i.z.{step}", f"i.n.{step}"], axis=1)
        node("Split", [f"gates.h.{step}"], [f"h.r.{step}", f"h.z.{step}", f"h.n.{step}"], axis=1)
        reset = node("Sigmoid", [node("Add", [f"i.r.{step}", f"h.r.{step}"], [f"r.sum.{step}"])], [f"r.{step}"])
        update = node("Sigmoid", [node("Add", [f"i.z.{step}", f"h.z.{step}"], [f"z.sum.{step}"])], [f"z.{step}"])
        gated = node("Mul", [reset, f"h.n.{step}"], [f"n.gated.{step}"])
        fresh = node("Tanh", [node("Add", [f"i.n.{step}", gated], [f"n.sum.{step}"])], [f"n.{step}"])
        first = node("Mul", [node("Sub", ["one", update], [f"z.rest.{step}"]), fresh], [f"moved.a.{step}"])
        moved = node("Add", [first, node("Mul", [update, state], [f"moved.b.{step}"])], [f"moved.{step}"])
        # The mark of the place, 0 or 1 whatever its value above one half, decides whether the state moves.
        keep = node("Cast", [node("Greater", [f"present.{step}", "half"], [f"held.{step}"])], [f"keep.{step}"],
                    to=TensorProto.FLOAT)
        kept = node("Mul", [node("Sub", ["one", keep], [f"keep.rest.{step}"]), state], [f"kept.{step}"])
        state = node("Add", [node("Mul", [keep, moved], [f"taken.{step}"]), kept], [f"state.{step}"])
    node("Reshape", [dense(state, "presence.weight", "presence.bias", "presence.out"),
                     constant("one_value", np.array([1], dtype=np.int64))], [LOGIT])
    if tensor("stem.0.weight").shape[1] != antennas + 1 \
            or tuple(tensor("cell.weight_ih").shape) != (3 * hidden, config["frame_features"] + context):
        raise ModelError("the weights are not those of the configuration, the array and the conditioning input")
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info(FRAMES, TensorProto.FLOAT, [1, steps, antennas, positions]),
         helper.make_tensor_value_info(MASK, TensorProto.FLOAT, [1, steps, positions]),
         helper.make_tensor_value_info(CONTEXT, TensorProto.FLOAT, [1, steps, context]),
         helper.make_tensor_value_info(PRESENT, TensorProto.FLOAT, [1, steps])],
        [helper.make_tensor_value_info(LOGIT, TensorProto.FLOAT, [1])], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION,
                              producer_name="ocudu-cuda-isac", producer_version="context-export/v1",
                              doc_string="gru in evaluation mode: frames [1, T, A, K], mask [1, T, K], context [1, T, C] "
                                         "and present [1, T] give presence_logit [1], float32")
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as error:
        raise ModelError(f"the exported graph is not a valid ONNX model: {error}") from None
    return model


def run_onnx(path, frames, mask, context, present):
    """One history through the graph with ONNX Runtime on the CPU: the presence logit, as a float."""
    import numpy as np

    from .cusense_cnn import ModelError

    try:
        import onnxruntime
    except ImportError as error:
        raise ModelError(f"ONNX Runtime is not installed in this interpreter: {error}") from None
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    feeds = {FRAMES: frames, MASK: mask, CONTEXT: context, PRESENT: present}
    made = session.run([LOGIT], {key: np.ascontiguousarray(value, dtype=np.float32) for key, value in feeds.items()})
    return float(made[0][0])
