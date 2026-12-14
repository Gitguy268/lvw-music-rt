"""Build the upstream Magenta RT 3 MLX sampler with weights in a chosen dtype."""
import mlx.core as mx
import sequence_layers.mlx as sl
from magenta_rt import paths
from magenta_rt.mlx import model, spectrostream, system
from magenta_rt.mlx import load_weights as lw


def build(dtype=mx.bfloat16, ckpt='mrt3_base.safetensors'):
  exp = model.get_model_class('mrt3_base')()
  exp.compute_dtype = dtype
  cfg = system.MagentaRTSampler.Config(
      depthformer=exp.depthformer_config(),
      spectrostream=spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
          rvq_truncation_level=exp.spectrostream.rvq_truncation_level, use_unique_codes=False),
      int16_outputs=False,
  )
  sampler = cfg.make()
  orig = lw.convert_to_bf16
  if dtype != mx.bfloat16:
    lw.convert_to_bf16 = lambda module: None
  try:
    lw.load_weights(sampler, paths.resolve_checkpoint(ckpt), num_input_channels=exp.input_num_channels)
  finally:
    lw.convert_to_bf16 = orig
  return exp, sampler


def decoder_logits(dec, targets, constants, training=False):
  """Teacher-forced logits (B, T, Q, V) for target tokens (B, T, Q).

  Same as upstream MultivariateDecoder.layer_with_emits, which calls the
  depth body as a function and so never ran in MLX."""
  from magenta_rt.mlx import depthformer as dfm
  b = targets.shape[0]
  x = targets.pad_time(pad_left=1, pad_right=0, valid=True, pad_value=dec.config.sos_id)
  emb = dec.embedder.layer(x, training=training)
  tin = emb.apply_values(dfm._mean_in_f32, axis=-2)[:, :-1]
  tout = dec.temporal_body.layer(tin, training=training, constants=constants)
  din = sl.Sequence.from_values(mx.concatenate([tout.values[..., None, :], emb.values[:, 1:, :-1]], axis=-2))
  out = dfm._unflatten_batch_time(dec.depth_body.layer(dfm._flatten_batch_time(din), training=training), batch_size=b)
  if dec.config.soft_cap_logits is not None:
    c = dec.config.soft_cap_logits
    out = out.apply_values(lambda v: mx.tanh(v / c) * c)
  return out
