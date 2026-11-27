package ma.enset.nn.layer;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.core.Neuron;
import java.util.Collections;
import java.util.List;

/**
 * PATTERN TEMPLATE METHOD : forward() fixe l'algorithme (somme -> activation -> mémorisation),
 * les sous-classes (InputLayer) peuvent redéfinir l'étape computeSums().
 */
public abstract class AbstractLayer implements Layer {
    protected final String name;
    protected final List<Neuron> neurons;
    private double[] lastInput, lastSums, lastOutput;

    protected AbstractLayer(String name, List<Neuron> neurons) {
        if (neurons == null || neurons.isEmpty()) throw new IllegalArgumentException("Une couche contient au moins un neurone");
        this.name = name; this.neurons = neurons;
    }

    /** Méthode patron (template method). */
    @Override
    public final double[] forward(double[] input) {
        lastInput = input.clone();
        lastSums = computeSums(input);          // étape 1 (redéfinissable)
        lastOutput = activate(lastSums);        // étape 2
        return lastOutput.clone();
    }

    /** Étape 1 : S_j = sum(X_i W_ij) + b_j pour chaque neurone. */
    protected double[] computeSums(double[] input) {
        double[] s = new double[neurons.size()];
        for (int j = 0; j < s.length; j++) s[j] = neurons.get(j).weightedSum(input);
        return s;
    }

    /** Étape 2 : fonction d'activation du neurone (ou de la couche si vectorielle). */
    protected double[] activate(double[] sums) {
        ActivationFunction f = neurons.get(0).getActivation();
        if (f.isVectorial()) return f.activateAll(sums);
        double[] out = new double[sums.length];
        for (int j = 0; j < out.length; j++) out[j] = neurons.get(j).activate(sums[j]);
        return out;
    }

    public List<Neuron> getNeurons() { return Collections.unmodifiableList(neurons); }
    public String getName() { return name; }
    public Layer unwrap() { return this; }
    public double[] getLastInput() { return lastInput; }
    public double[] getLastSums() { return lastSums; }
    public double[] getLastOutput() { return lastOutput; }
}
