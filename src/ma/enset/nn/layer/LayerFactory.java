package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;
import java.util.List;

/** PATTERN FACTORY METHOD (statique) : instancie le bon type de couche. */
public final class LayerFactory {
    private LayerFactory() {}
    public static Layer create(LayerType type, String name, List<Neuron> neurons) {
        switch (type) {
            case INPUT:  return new InputLayer(name, neurons);
            case HIDDEN: return new HiddenLayer(name, neurons);
            case OUTPUT: return new OutputLayer(name, neurons);
            default: throw new IllegalArgumentException("Type inconnu " + type);
        }
    }
}
