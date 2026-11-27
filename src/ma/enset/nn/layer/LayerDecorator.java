package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;
import java.util.List;

/**
 * PATTERN DECORATOR : "Decorator" abstrait. Enveloppe une Layer (ou un autre décorateur) et
 * ajoute dynamiquement un comportement en post-traitement de forward().
 */
public abstract class LayerDecorator implements Layer {
    protected final Layer wrapped;
    protected LayerDecorator(Layer wrapped) { this.wrapped = wrapped; }

    public final double[] forward(double[] input) { return transform(wrapped.forward(input)); }
    /** Fonctionnalité supplémentaire apportée à la sortie de la couche. */
    protected abstract double[] transform(double[] output);

    public List<Neuron> getNeurons() { return wrapped.getNeurons(); }
    public LayerType getType() { return wrapped.getType(); }
    public String getName() { return wrapped.getName(); }
    public Layer unwrap() { return wrapped.unwrap(); }
    public double[] getLastInput() { return wrapped.getLastInput(); }
    public double[] getLastSums() { return wrapped.getLastSums(); }
    public double[] getLastOutput() { return wrapped.getLastOutput(); }
}
