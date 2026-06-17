/**
 * ================================================
 * Perceptron — Implementasi Model Perceptron
 * Jaringan Saraf Tiruan (JST)
 * ================================================
 *
 * Arsitektur:
 *   Input (x1, x2) → Weighted Sum (Σ) → Step Function → Output (y)
 *
 * Rumus:
 *   net = Σ(xi * wi) + bias
 *   output = f(net), dimana f = step function (binary 0/1)
 *   w_new = w_old + α × (target - output) × xi
 *   bias_new = bias_old + α × (target - output)
 */

class Perceptron {
  /**
   * @param {number} numInputs   - Jumlah input neuron (default 2)
   * @param {number} learningRate - Learning rate α (default 0.1)
   * @param {number} threshold   - Threshold θ untuk step function (default 0)
   */
  constructor(numInputs = 2, learningRate = 0.1, threshold = 0) {
    this.numInputs = numInputs;
    this.learningRate = learningRate;
    this.threshold = threshold;
    this.weights = [];
    this.bias = 0;
    this.trained = false;
    this.history = []; // training history per epoch
    this.initWeights();
  }

  /**
   * Inisialisasi bobot dan bias secara random (range -0.3 ~ 0.3)
   */
  initWeights() {
    this.weights = [];
    for (let i = 0; i < this.numInputs; i++) {
      this.weights.push(
        parseFloat((Math.random() * 0.6 - 0.3).toFixed(4))
      );
    }
    this.bias = parseFloat((Math.random() * 0.6 - 0.3).toFixed(4));
    this.trained = false;
    this.history = [];
  }

  /**
   * Fungsi Aktivasi — Step Function (Bipolar)
   * @param {number} net - Nilai net (weighted sum + bias)
   * @returns {number} 1 jika net > θ, 0 jika net = θ, -1 jika net < θ
   */
  activate(net) {
    if (net > this.threshold) return 1;
    if (net < this.threshold) return -1;
    return 0; // net === threshold
  }

  /**
   * Forward Pass — Prediksi output untuk input tertentu
   * @param {number[]} inputs - Array input [x1, x2, ...]
   * @returns {{ net: number, output: number }}
   */
  predict(inputs) {
    let net = this.bias;
    for (let i = 0; i < inputs.length; i++) {
      net += inputs[i] * this.weights[i];
    }
    return {
      net: parseFloat(net.toFixed(6)),
      output: this.activate(net),
    };
  }

  /**
   * Training — Latih Perceptron dengan dataset
   *
   * @param {Array<{inputs: number[], target: number}>} dataset
   * @param {number} maxEpoch - Maksimum jumlah epoch
   * @returns {Array} Training history (detail per epoch)
   */
  train(dataset, maxEpoch = 100) {
    this.history = [];

    for (let epoch = 0; epoch < maxEpoch; epoch++) {
      let totalError = 0;
      const epochDetail = {
        epoch: epoch + 1,
        samples: [],
        totalError: 0,
        weightsAfter: [],
        biasAfter: 0,
      };

      for (const sample of dataset) {
        const inputs = sample.inputs;
        const target = sample.target;
        const { net, output } = this.predict(inputs);
        const match = output === target;
        if (!match) totalError++;

        const sampleDetail = {
          inputs: [...inputs],
          target,
          net,
          output,
          match,
          weightsBefore: [...this.weights],
          biasBefore: this.bias,
        };

        // Update bobot jika output ≠ target
        // Rumus: w_new = w_old + α × (target - output) × x_i
        if (!match) {
          const delta = target - output; // ini akan bernilai 2 atau -2 pada bipolar
          for (let i = 0; i < this.weights.length; i++) {
            this.weights[i] = parseFloat(
              (this.weights[i] + this.learningRate * delta * inputs[i]).toFixed(4)
            );
          }

          // bias_new = bias_old + α × target (Khusus menyesuaikan hitungan manual user)
          this.bias = parseFloat(
            (this.bias + this.learningRate * target).toFixed(4)
          );
        }

        sampleDetail.weightsAfter = [...this.weights];
        sampleDetail.biasAfter = this.bias;
        epochDetail.samples.push(sampleDetail);
      }

      epochDetail.totalError = totalError;
      epochDetail.weightsAfter = [...this.weights];
      epochDetail.biasAfter = this.bias;
      this.history.push(epochDetail);

      // Konvergen — semua error = 0
      if (totalError === 0) {
        this.trained = true;
        return this.history;
      }
    }

    // Tidak konvergen dalam maxEpoch
    this.trained = true;
    return this.history;
  }

  /**
   * Set bobot dan bias secara manual
   * @param {number[]} weights - Array bobot [w1, w2, ...]
   * @param {number} bias - Nilai bias
   */
  setWeights(weights, bias) {
    this.weights = weights.map((w) => parseFloat(w.toFixed(4)));
    this.bias = parseFloat(bias.toFixed(4));
    this.trained = false;
    this.history = [];
  }

  /**
   * Dapatkan bobot dan bias saat ini
   * @returns {{ weights: number[], bias: number }}
   */
  getWeights() {
    return {
      weights: [...this.weights],
      bias: this.bias,
    };
  }

  /**
   * Cek apakah training sudah konvergen
   * @returns {boolean}
   */
  isConverged() {
    if (this.history.length === 0) return false;
    return this.history[this.history.length - 1].totalError === 0;
  }
}
