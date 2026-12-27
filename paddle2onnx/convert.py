# Copyright (c) 2022  PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import errno
import os
import paddle
import tempfile
import paddle2onnx.paddle2onnx_cpp2py_export as c_p2o
from paddle2onnx.utils import logging, paddle2onnx_export_configs
from contextlib import contextmanager
from paddle.decomposition import decomp
from paddle.base.executor import global_scope
import shutil
import traceback

PADDLE2ONNX_EXPORT_TEMP_DIR = None


def _walk_graphs(graph):
    """Yield a graph and every subgraph nested in its nodes' attributes."""
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.HasField("g"):
                for sub in _walk_graphs(attr.g):
                    yield sub
            for sub_graph in attr.graphs:
                for sub in _walk_graphs(sub_graph):
                    yield sub


def _collect_value_info_names(graph):
    """The intermediate tensors the exporter itself annotated with a shape.

    Flattened over subgraphs on purpose: folding can delete nodes, so the
    subgraphs of the folded model cannot be matched to those of the original
    positionally. Tensor names are unique across the exported model, so one set
    is enough.
    """
    return set(vi.name for g in _walk_graphs(graph) for vi in g.value_info)


def _drop_inferred_value_info(graph, exporter_value_infos):
    """Keep only the value_info the exporter produced, drop the folder's own.

    Polygraphy annotates the folded graph with the results of its symbolic
    shape inference. Those annotations are optional in ONNX -- every runtime
    infers shapes for itself -- but onnxruntime trusts them when it plans which
    buffers a node may reuse, so a *wrong* one is not a lost optimisation, it is
    a crash at the first inference, long after the model has loaded cleanly.

    The inference is wrong on the yolov3 head, where all three slices of the
    prediction tensor (box / objectness / class scores) have a symbolic channel
    dimension: the broadcasting Mul that follows makes the inference merge those
    dimensions with each other and eventually with the constant 4 of the box
    branch, so the class-score tensor is annotated [1, 3, 76, 76, 4] while it is
    really [1, 3, 76, 76, 80]. ORT then plans to reuse the objectness buffer for
    it and aborts.

    The C++ exporter annotates only what it knows first-hand (graph inputs and
    outputs, and the boundaries of while blocks), so dropping the rest costs
    nothing and cannot contradict the graph.
    """
    for g in _walk_graphs(graph):
        keep = [vi for vi in g.value_info if vi.name in exporter_value_infos]
        if len(keep) != len(g.value_info):
            del g.value_info[:]
            g.value_info.extend(keep)


def _restore_io_shapes(folded_graph, original_graph):
    """Put back the input/output shapes the exporter declared.

    Constant folding must not change the model's signature, but Polygraphy
    writes the results of its symbolic shape inference onto the graph inputs as
    well as onto intermediates -- and that inference is not sound. On CenterNet
    it decides that `scale_factor` has 100 rows, because 100 is the head's
    max-detections constant and the inference merges the two dimensions, so the
    folded model rejects the [1, 2] every other detector takes and cannot be
    driven at all. The exporter derived these shapes from the Paddle program's
    own `pd_op.data` types; nothing downstream is entitled to sharpen them.
    """
    for folded, original in ((folded_graph.input, original_graph.input),
                             (folded_graph.output, original_graph.output)):
        declared = {vi.name: vi.type for vi in original}
        for vi in folded:
            if vi.name in declared:
                vi.type.CopyFrom(declared[vi.name])


def _external_data_name(save_file, external_file):
    """Name of the file for the weights of a model over protobuf's 2 GiB limit.

    The graph refers to it by name, relative to its own directory.
    """
    graph_name = os.path.basename(save_file)
    if not external_file:
        return graph_name + ".data"
    data_dir, name = os.path.split(external_file)
    # A bare name is beside the graph, whatever the working directory.
    if data_dir and os.path.realpath(data_dir) != os.path.realpath(
        os.path.dirname(os.path.abspath(save_file))
    ):
        raise ValueError(
            f"external_file ({external_file}) must be in the directory of "
            f"save_file ({save_file})."
        )
    if not name or name == graph_name:
        raise ValueError(
            f"external_file ({external_file}) must name a file other than "
            f"save_file ({save_file})."
        )
    return name


def _references(graph, name):
    """Whether the graph keeps a tensor in the external file `name`."""
    import onnx

    tensors = list(graph.initializer)
    for node in graph.node:
        for attr in node.attribute:
            tensors.append(attr.t)
            tensors.extend(attr.tensors)
            if any(_references(g, name) for g in [attr.g, *attr.graphs]):
                return True
    return any(
        t.data_location == onnx.TensorProto.EXTERNAL
        and any(e.key == "location" and e.value == name for e in t.external_data)
        for t in tensors
    )


def _stale_external_data(save_file):
    """The default external data file of the model now at save_file, if any.

    Only a file under that name and in use by that model: any other one may
    belong to something else.
    """
    path = os.path.abspath(save_file) + ".data"
    if not os.path.isfile(path) or not os.path.isfile(save_file):
        return None
    try:
        import onnx

        model = onnx.load(save_file, load_external_data=False)
        return path if _references(model.graph, os.path.basename(path)) else None
    except Exception:  # not a model that can be read: leave the file alone
        return None


def _replace_files(moves, backup_dir):
    """Move each (source, target); on a failure, put the old targets back.

    The old files leave first, the graph being the last of `moves`: at no point
    is an old graph beside new weights.
    """
    saved, placed = [], []
    try:
        for i, (_, target) in reversed(list(enumerate(moves))):
            if os.path.lexists(target):
                if os.path.isdir(target) or not os.access(target, os.W_OK):
                    raise PermissionError(f"Cannot overwrite {target}.")
                backup = os.path.join(backup_dir, f"old_{i}")
                os.replace(target, backup)
                saved.append((backup, target))
        for source, target in moves:
            os.replace(source, target)
            placed.append(target)
    except BaseException:
        for target in placed:
            os.remove(target)
        for backup, target in reversed(saved):
            os.replace(backup, target)
        raise


def _save(save_file, write):
    """write(path) a file, then put it in the place of save_file.

    What is at save_file stays until the new file is complete, unless it cannot
    be replaced (a mount point, a directory that is read-only): it is then
    written in place.
    """
    in_place = (errno.EACCES, errno.EPERM, errno.EROFS, errno.EBUSY, errno.EXDEV)
    target = os.path.realpath(save_file)
    folder = None
    if not os.path.exists(target) or (
        os.path.isfile(target) and os.access(target, os.W_OK)
    ):
        try:
            folder = tempfile.mkdtemp(
                prefix=".paddle2onnx_", dir=os.path.dirname(target)
            )
        except OSError as error:
            if error.errno not in in_place:
                raise
    if folder is None:
        write(save_file)
        return
    try:
        path = os.path.join(folder, os.path.basename(save_file))
        write(path)
        if os.path.exists(target):
            shutil.copymode(target, path)
        try:
            os.replace(path, target)
        except OSError as error:
            if error.errno not in in_place:
                raise
            write(save_file)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def get_tmp_dir_and_file(model_filename, suffix=""):
    global PADDLE2ONNX_EXPORT_TEMP_DIR
    if PADDLE2ONNX_EXPORT_TEMP_DIR is None:
        PADDLE2ONNX_EXPORT_TEMP_DIR = tempfile.mkdtemp()
    model_file_path, _ = os.path.splitext(model_filename)
    new_model_file_path = os.path.join(
        PADDLE2ONNX_EXPORT_TEMP_DIR, os.path.basename(model_file_path) + suffix
    )
    new_model_file_name = new_model_file_path + ".json"
    new_params_file_name = new_model_file_path + ".pdiparams"
    return (
        model_file_path,
        new_model_file_path,
        new_model_file_name,
        new_params_file_name,
    )


def compare_programs(original_program, new_program):
    """Compares two pir programs' operations."""
    original_ops = [op.name() for op in original_program.global_block().ops]
    new_ops = [op.name() for op in new_program.global_block().ops]
    return original_ops == new_ops


def save_program(program, new_model_file_path):
    place = paddle.CPUPlace()
    exe = paddle.static.Executor(place)
    # Find feed and fetch operations
    feed, fetch = [], []
    # TODO(wangmingkai02): need double check it
    for op in program.global_block().ops:
        if op.name() == "pd_op.feed":
            feed.extend(op.results())
        if op.name() == "pd_op.fetch" or op.name() == "builtin.shadow_output":
            fetch.extend(op.operands_source())
    with paddle.pir_utils.IrGuard():
        paddle.static.save_inference_model(
            new_model_file_path, feed, fetch, exe, program=program
        )


def load_parameter(program):
    params = []
    opts = []
    for var in program.list_vars():
        if var.is_parameter or var.get_defining_op().name() == "builtin.parameter":
            params.append(var)
        elif var.persistable and var.get_defining_op().name() == "pd_op.data":
            opts.append(var)
    vars_list = params + opts
    vars = [var for var in vars_list if var.persistable]
    if vars is None:
        return
    place = paddle.CPUPlace()
    exe = paddle.static.Executor(place)
    paddle.base.libpaddle.pir.create_loaded_parameter(
        vars, global_scope(), exe._default_executor
    )


def decompose_program(model_filename):
    """Decomposes the given pir program."""
    model_file_path, new_model_file_path, new_model_file_name, new_params_file_name = (
        get_tmp_dir_and_file(model_filename, "_decompose")
    )
    model = paddle.jit.load(model_file_path)
    new_program = model.program().clone()
    with decomp.prim_guard():
        decomp.decompose_dist_program(new_program)

    if compare_programs(model.program(), new_program):
        return model_filename

    load_parameter(new_program)
    save_program(new_program, new_model_file_path)
    return new_model_file_name


def get_old_ir_guard():
    # For old version of PaddlePaddle, do nothing guard is returned.
    @contextmanager
    def dummy_guard():
        yield

    if not hasattr(paddle, "pir_utils"):
        return dummy_guard
    pir_utils = paddle.pir_utils
    if not hasattr(pir_utils, "DygraphOldIrGuard"):
        return dummy_guard
    return pir_utils.DygraphOldIrGuard


def export(
    model_filename,
    params_filename,
    save_file=None,
    opset_version=7,
    auto_upgrade_opset=True,
    dist_prim_all=False,
    verbose=False,
    enable_onnx_checker=True,
    enable_experimental_op=True,
    enable_optimize=True,
    custom_op_info=None,
    deploy_backend="onnxruntime",
    calibration_file="",
    external_file="",
    export_fp16_model=False,
    optimize_tool="polygraphy",
):
    global PADDLE2ONNX_EXPORT_TEMP_DIR
    # check model_filename
    assert os.path.exists(
        model_filename
    ), f"Model file {model_filename} does not exist."
    if not os.path.exists(params_filename):
        logging.warning(
            f"Params file {params_filename} does not exist, "
            + "the exported onnx model will not contain weights."
        )
        params_filename = ""

    # The exporter writes the external data itself, and only when the model is
    # over the limit. It does so in a directory of its own, so that a failed
    # conversion does not overwrite the data of the model it was to replace.
    staging_dir = None
    has_external_data = False
    stale_data = None
    if save_file is not None:
        save_dir = os.path.dirname(os.path.abspath(save_file))
        data_name = _external_data_name(save_file, external_file)
        stale_data = _stale_external_data(save_file)
        try:
            staging_dir = tempfile.mkdtemp(prefix=".paddle2onnx_", dir=save_dir)
            external_file = os.path.join(staging_dir, data_name)
        except OSError:  # only a model over the limit needs it
            external_file = ""

    try:
        if model_filename.endswith(".pdmodel"):
            # translate old ir program to pir program
            logging.warning(
                "The .pdmodel file is deprecated in paddlepaddle 3.0"
                + " and will be removed in the future."
                + " Try to convert from .pdmodel file to json file."
            )
            (
                model_file_path,
                new_model_file_path,
                new_model_file_name,
                new_params_file_name,
            ) = get_tmp_dir_and_file(model_filename, "_pt")
            if os.path.exists(params_filename):
                place = paddle.CPUPlace()
                exe = paddle.static.Executor(place)
                with paddle.pir_utils.OldIrGuard():
                    [inference_program, feed_target_names, fetch_targets] = (
                        paddle.static.load_inference_model(model_file_path, exe)
                    )
                if verbose:
                    logging.info("The original inference program is:\n")
                    logging.info(f"{inference_program}\n\n")
                program = paddle.pir.translate_to_pir(inference_program.desc)
                # TODO(wangmingkai02): Do we need to call load_parameter(program) here?
                load_parameter(program)
                save_program(program, new_model_file_path)
                params_filename = new_params_file_name
                if not os.path.exists(new_params_file_name):
                    raise RuntimeError(
                        f"Program Tranlator failed due to params file {new_params_file_name} does not exist."
                    )
            else:
                with paddle.pir_utils.OldIrGuard():
                    program = paddle.load(model_filename)
                    pir_program = paddle.pir.translate_to_pir(program.desc)
                with paddle.pir_utils.IrGuard():
                    paddle.save(pir_program, new_model_file_name)
            if not os.path.exists(new_model_file_name):
                raise RuntimeError(
                    f"Program Tranlator failed due to json file {new_model_file_name} does not exist."
                )
            model_filename = new_model_file_name
            if verbose:
                logging.info("Complete the conversion from .pdmodel to json file.")

        if paddle.get_flags("FLAGS_enable_pir_api")["FLAGS_enable_pir_api"]:
            if dist_prim_all and auto_upgrade_opset:
                if verbose:
                    logging.info("Try to decompose program ...")
                # TODO(wangmingkai02): Do we need to update params_filename here?
                model_filename = decompose_program(model_filename)
                if verbose:
                    logging.info("Complete the decomposition of combined operators.")

        if verbose and PADDLE2ONNX_EXPORT_TEMP_DIR is not None:
            logging.info(
                f"Intermediate model and param files are saved at {PADDLE2ONNX_EXPORT_TEMP_DIR}"
            )

        deploy_backend = deploy_backend.lower()
        if custom_op_info is None:
            onnx_model_str = c_p2o.export(
                model_filename,
                params_filename,
                opset_version,
                auto_upgrade_opset,
                verbose,
                enable_onnx_checker,
                enable_experimental_op,
                enable_optimize,
                {},
                deploy_backend,
                calibration_file,
                external_file,
                export_fp16_model,
            )
        else:
            onnx_model_str = c_p2o.export(
                model_filename,
                params_filename,
                opset_version,
                auto_upgrade_opset,
                verbose,
                enable_onnx_checker,
                enable_experimental_op,
                enable_optimize,
                custom_op_info,
                deploy_backend,
                calibration_file,
                external_file,
                export_fp16_model,
            )
        if onnx_model_str and staging_dir and os.path.exists(external_file):
            has_external_data = True
            graph_file = os.path.join(staging_dir, "graph")
            with open(graph_file, "wb") as f:
                f.write(onnx_model_str)
            _replace_files(
                [
                    (external_file, os.path.join(save_dir, data_name)),
                    (graph_file, os.path.abspath(save_file)),
                ],
                staging_dir,
            )
    except Exception as error:
        if has_external_data:  # converted, but not written
            raise
        logging.error(f"Failed to convert PaddlePaddle model: {error}.")
        logging.error(traceback.print_exc())
        raise
    finally:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)
        if (
            os.environ.get("P2O_KEEP_TEMP_MODEL", "0").lower()
            not in [
                "1",
                "true",
                "on",
            ]
            and PADDLE2ONNX_EXPORT_TEMP_DIR is not None
        ):
            logging.warning(
                "Intermediate model and param files will be deleted,"
                + " if you want to keep them, please set env variable `P2O_KEEP_TEMP_MODEL` to True."
            )
            shutil.rmtree(PADDLE2ONNX_EXPORT_TEMP_DIR, ignore_errors=True)
            PADDLE2ONNX_EXPORT_TEMP_DIR = None

    # An empty result means the C++ exporter refused the model (e.g. unsupported
    # operators). Writing it out would leave a 0-byte "model.onnx" behind and
    # report success, so fail loudly instead.
    if not onnx_model_str:
        raise RuntimeError(
            "Paddle2ONNX conversion failed: the exporter returned an empty "
            "model. See the [ERROR][Paddle2ONNX] message above for the cause."
        )

    if save_file is not None:

        def write_model(path):
            with open(path, "wb") as f:
                f.write(onnx_model_str)

        # if optimize_tool == "onnxsim":
        #     try:
        #         logging.info(
        #             "Try to perform optimization on the ONNX model with Onnx Simplifier."
        #         )
        #         import io
        #         import onnx
        #         from onnxsim import simplify
        #         model_stream = io.BytesIO(onnx_model_str)
        #         onnx_model = onnx.load_model(model_stream)
        #         simplified_model, check = simplify(onnx_model)
        #         if check:
        #             onnx.save(simplified_model, save_file)
        #         else:
        #             logging.warning(f"Fail to simplify onnx model. Skip simplifying.")
        #     except Exception as error:
        #         logging.warning(
        #             f"Fail to simplify onnx model with error: {error}. Skip simplifying."
        #         )
        #         with open(save_file, "wb") as f:
        #             f.write(onnx_model_str)
        if has_external_data:
            # Both tools serialise the whole model, which is what cannot be done
            # here.
            if optimize_tool in ("onnxoptimizer", "polygraphy"):
                logging.warning(
                    f"The model is over 2 GiB: {optimize_tool} is skipped, and "
                    f"the weights are saved in {data_name}, which must stay "
                    "beside the ONNX file."
                )
        elif optimize_tool == "onnxoptimizer":
            try:
                logging.info(
                    "Try to perform optimization on the ONNX model with onnxoptimizer."
                )
                import io
                import onnx
                import onnxoptimizer

                model_stream = io.BytesIO(onnx_model_str)
                onnx_model = onnx.load_model(model_stream)
                passes = [
                    "eliminate_deadend",
                    # "eliminate_identity", # some identity is useful in while block
                    "extract_constant_to_initializer",
                    "eliminate_unused_initializer",
                    "eliminate_duplicate_initializer",
                    "eliminate_nop_cast",
                ]
                optimized_model = onnxoptimizer.optimize(onnx_model, passes)
                onnx.checker.check_model(optimized_model, full_check=True)
                _save(save_file, lambda path: onnx.save(optimized_model, path))
            except Exception as error:
                logging.warning(
                    f"Fail to optimize onnx model with error: {error}. Skip onnxoptimizer."
                )
                _save(save_file, write_model)
        elif optimize_tool == "polygraphy":
            try:
                logging.info(
                    "Try to perform constant folding on the ONNX model with Polygraphy."
                )
                os.environ["POLYGRAPHY_AUTOINSTALL_DEPS"] = "1"
                import io
                import onnx
                from polygraphy.backend.onnx import fold_constants

                model_stream = io.BytesIO(onnx_model_str)
                onnx_model = onnx.load_model(model_stream)
                exporter_value_infos = _collect_value_info_names(onnx_model.graph)
                # A snapshot: fold_constants may rewrite the model in place.
                exporter_io = onnx.GraphProto()
                exporter_io.input.extend(onnx_model.graph.input)
                exporter_io.output.extend(onnx_model.graph.output)
                folded_model = fold_constants(onnx_model)
                _drop_inferred_value_info(folded_model.graph, exporter_value_infos)
                _restore_io_shapes(folded_model.graph, exporter_io)
                onnx.checker.check_model(folded_model, full_check=True)
                origin_rank_list = []
                folded_rank_list = []
                for output in onnx_model.graph.output:
                    origin_rank_list.append(
                        len(output.type.tensor_type.shape.dim)
                        if output.type.tensor_type.HasField("shape")
                        else None
                    )
                for output in folded_model.graph.output:
                    folded_rank_list.append(
                        len(output.type.tensor_type.shape.dim)
                        if output.type.tensor_type.HasField("shape")
                        else None
                    )
                if len(origin_rank_list) != len(folded_rank_list) or any(
                    origin_rank_list[i] != folded_rank_list[i]
                    for i in range(len(origin_rank_list))
                ):
                    raise ValueError(
                        "The ranks of outputs in the original and folded model are inconsistent."
                    )
                _save(save_file, lambda path: onnx.save(folded_model, path))
            except Exception as error:
                logging.warning(
                    f"Fail to fold onnx model with error: {error}. Skip folding."
                )
                _save(save_file, write_model)
        else:
            _save(save_file, write_model)
        # The model that was here kept its weights in a file this one does not use.
        if stale_data and not (
            has_external_data and data_name == os.path.basename(stale_data)
        ):
            os.remove(stale_data)
        logging.info("ONNX model saved in {}.".format(save_file))
    else:
        return onnx_model_str


def dygraph2onnx(layer, save_file, input_spec=None, opset_version=9, **configs):
    paddle_model_dir = tempfile.mkdtemp()
    try:
        save_configs, export_configs = paddle2onnx_export_configs(configs)
        if paddle.get_flags("FLAGS_enable_pir_api")["FLAGS_enable_pir_api"]:
            model_file = os.path.join(paddle_model_dir, "model.json")
        else:
            model_file = os.path.join(paddle_model_dir, "model.pdmodel")
        paddle.jit.save(
            layer, os.path.join(paddle_model_dir, "model"), input_spec, **save_configs
        )
        if not os.path.isfile(model_file):
            raise ValueError("Failed to save static PaddlePaddle model.")
        logging.info("Static PaddlePaddle model saved in {}.".format(paddle_model_dir))
        params_file = os.path.join(paddle_model_dir, "model.pdiparams")
        if not os.path.isfile(params_file):
            params_file = ""
        export(model_file, params_file, save_file, opset_version, **export_configs)
    except Exception as err:
        logging.error(f"Failed to convert PaddlePaddle model due to {err}.")
    finally:
        if os.environ.get("P2O_KEEP_TEMP_MODEL", "0").lower() not in [
            "1",
            "true",
            "on",
        ]:
            logging.warning(
                "Static PaddlePaddle model will be deleted, if you want to keep it,"
                + " please set env variable `P2O_KEEP_TEMP_MODEL` to True."
            )
            shutil.rmtree(paddle_model_dir, ignore_errors=True)
