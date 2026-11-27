package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;
import java.util.List;

/** Couche d'entrée : pas de connexions entrantes, les neurones relaient X (activation Identity). */
public class InputLayer extends AbstractLayer {
    public InputLayer(String name, List<Neuron> neurons) { super(name, neurons); }
    public LayerType getType() { return LayerType.INPUT; }

    @Override
    protected double[] computeSums(double[] input) {
        if (input.length != neurons.size())
            throw new IllegalArgumentException("Taille d'entrée attendue " + neurons.size() + " mais reçu " + input.length);
        return input.clone();
    }
}
