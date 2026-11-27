package ma.enset.nn.layer;

import java.util.Random;

/** Décorateur concret : Dropout (met à zéro une fraction des sorties et rééchelonne les autres). */
public class DropoutDecorator extends LayerDecorator {
    private final double rate;
    private final Random rnd;
    private boolean active = true;

    public DropoutDecorator(Layer wrapped, double rate, long seed) {
        super(wrapped);
        if (rate < 0 || rate >= 1) throw new IllegalArgumentException("rate dans [0,1[");
        this.rate = rate; this.rnd = new Random(seed);
    }
    public void setActive(boolean active) { this.active = active; }

    @Override
    protected double[] transform(double[] out) {
        if (!active) return out;
        double[] r = new double[out.length];
        for (int i = 0; i < out.length; i++) r[i] = rnd.nextDouble() < rate ? 0.0 : out[i] / (1 - rate);
        return r;
    }
}
