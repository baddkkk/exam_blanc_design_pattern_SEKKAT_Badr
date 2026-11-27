package ma.enset.nn.layer;

/** Décorateur concret : borne chaque sortie dans [min, max]. */
public class ClippingDecorator extends LayerDecorator {
    private final double min, max;
    public ClippingDecorator(Layer wrapped, double min, double max) {
        super(wrapped);
        if (min > max) throw new IllegalArgumentException("min > max");
        this.min = min; this.max = max;
    }
    @Override
    protected double[] transform(double[] out) {
        double[] r = new double[out.length];
        for (int i = 0; i < r.length; i++) r[i] = Math.max(min, Math.min(max, out[i]));
        return r;
    }
}
