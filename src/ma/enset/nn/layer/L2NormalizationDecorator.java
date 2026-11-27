package ma.enset.nn.layer;

/** Décorateur concret : normalisation L2 du vecteur de sortie (norme = 1). */
public class L2NormalizationDecorator extends LayerDecorator {
    public L2NormalizationDecorator(Layer wrapped) { super(wrapped); }

    @Override
    protected double[] transform(double[] out) {
        double n = 0; for (double v : out) n += v * v;
        n = Math.sqrt(n);
        if (n == 0) return out;
        double[] r = new double[out.length];
        for (int i = 0; i < r.length; i++) r[i] = out[i] / n;
        return r;
    }
}
