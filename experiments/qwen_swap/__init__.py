"""Neuron-replacement fine-tuning of a pretrained Qwen2.5 model.

Swaps the SwiGLU MLP nonlinearity for an adaptive hard-threshold spike gate
and/or the MLP input projections for bipolar-stochastic (matrix) linears, then
full fine-tunes on ClimbMix and compares to a dense fine-tuning control.
"""
