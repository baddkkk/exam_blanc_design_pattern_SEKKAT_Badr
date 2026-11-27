package ma.enset.nn.network;

import ma.enset.nn.core.Connection;
import ma.enset.nn.core.Neuron;
import ma.enset.nn.layer.Layer;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Descente de gradient stochastique avec rétropropagation.
 * - sortie SoftMax : perte = entropie croisée, delta = sortie - cible
 * - sinon : perte = 1/2 * somme (sortie - cible)^2, delta = (sortie - cible) * f'(S)
 * L'apprentissage opère sur les couches "noyau" (unwrap) : les décorateurs ne s'appliquent qu'à l'inférence.
 */
public class BackpropagationStrategy implements TrainingStrategy {
    private final Random rnd;
    public BackpropagationStrategy(long seed) { this.rnd = new Random(seed); }

    @Override
    public double train(List<Layer> layers, double[][] X, double[][] Y, int epochs, double lr, ProgressListener listener) {
        List<Layer> cores = new ArrayList<>();
        for (Layer l : layers) cores.add(l.unwrap());
        int n = X.length; int[] order = new int[n]; for (int i = 0; i < n; i++) order[i] = i;
        double loss = 0;
        for (int e = 1; e <= epochs; e++) {
            shuffle(order);
            double total = 0;
            for (int s : order) total += step(cores, X[s], Y[s], lr);
            loss = total / n;
            if (listener != null) listener.onEpoch(e, epochs, loss);
        }
        return loss;
    }

    private double step(List<Layer> cores, double[] x, double[] t, double lr) {
        double[] out = x;
        for (Layer c : cores) out = c.forward(out);

        Layer last = cores.get(cores.size() - 1);
        boolean soft = last.getNeurons().get(0).getActivation().isVectorial();
        double[] delta = new double[out.length]; double loss = 0;
        for (int j = 0; j < out.length; j++) {
            if (soft) { delta[j] = out[j] - t[j]; loss -= t[j] * Math.log(out[j] + 1e-12); }
            else {
                double err = out[j] - t[j]; loss += 0.5 * err * err;
                delta[j] = err * last.getNeurons().get(j).getActivation().derivative(last.getLastSums()[j]);
            }
        }
        for (int l = cores.size() - 1; l >= 1; l--) {
            Layer core = cores.get(l), prev = cores.get(l - 1);
            boolean propagate = l - 1 >= 1;
            double[] deltaPrev = propagate ? new double[prev.size()] : null;
            double[] in = core.getLastInput();
            for (int j = 0; j < core.size(); j++) {
                Neuron nj = core.getNeurons().get(j); double d = delta[j];
                for (Connection c : nj.getIncoming()) {
                    int i = c.getSource().getIndex();
                    if (propagate) deltaPrev[i] += c.getWeight() * d;     // poids AVANT mise à jour
                    c.adjust(-lr * d * in[i]);
                }
                nj.setBias(nj.getBias() - lr * d);
            }
            if (propagate) {
                for (int i = 0; i < deltaPrev.length; i++) {
                    var f = prev.getNeurons().get(i).getActivation();
                    if (f.isVectorial()) throw new IllegalStateException("Fonction vectorielle non supportée en couche cachée");
                    deltaPrev[i] *= f.derivative(prev.getLastSums()[i]);
                }
                delta = deltaPrev;
            }
        }
        return loss;
    }

    private void shuffle(int[] a) {
        for (int i = a.length - 1; i > 0; i--) { int k = rnd.nextInt(i + 1); int tmp = a[i]; a[i] = a[k]; a[k] = tmp; }
    }
}
