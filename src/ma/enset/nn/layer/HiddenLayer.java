package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;
import java.util.List;

public class HiddenLayer extends AbstractLayer {
    public HiddenLayer(String name, List<Neuron> neurons) { super(name, neurons); }
    public LayerType getType() { return LayerType.HIDDEN; }
}
