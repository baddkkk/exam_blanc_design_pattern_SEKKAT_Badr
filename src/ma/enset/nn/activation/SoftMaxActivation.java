package ma.enset.nn.activation;

/**
 * SoftMax : f(z)_i = e^{z_i} / sum_k e^{z_k}.
 * Fonction vectorielle : elle ne peut pas être évaluée neurone par neurone,
 * c'est la couche qui l'applique à l'ensemble des sommes pondérées.
 */
public class SoftMaxActivation implements ActivationFunction {
    public String name() { return "softmax"; }
    public boolean isVectorial() { return true; }

    public double activate(double x) {
        throw new UnsupportedOperationException("SoftMax est vectorielle : utiliser activateAll()");
    }
    public double derivative(double x) {
        throw new UnsupportedOperationException("Pour SoftMax + entropie croisée, delta = sortie - cible");
    }
    @Override
    public double[] activateAll(double[] z) {
        double max = Double.NEGATIVE_INFINITY;
        for (double v : z) max = Math.max(max, v);        // stabilité numérique
        double sum = 0; double[] r = new double[z.length];
        for (int i = 0; i < z.length; i++) { r[i] = Math.exp(z[i] - max); sum += r[i]; }
        for (int i = 0; i < z.length; i++) r[i] /= sum;
        return r;
    }
}
