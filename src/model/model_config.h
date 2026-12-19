#pragma once

// Shape of the transformer. The seven numbers are exactly the ones stored in the header of
// weights.bin, in the same order.

namespace tinyllm {

struct ModelConfig {
  int vocabSize = 1024;
  int dModel = 256;
  int numLayers = 6;
  int numHeads = 4;
  int context = 256;   // maximum number of positions (rows of the learned position table)
  int convWidth = 4;   // the causal convolution looks at the token and the convWidth - 1 before it
  int window = 0;      // 0: attend to every earlier token; w > 0: only the last w tokens (itself included)

  int headDim() const { return dModel / numHeads; }
  int mlpHidden() const { return 4 * dModel; }
};

}  // namespace tinyllm
