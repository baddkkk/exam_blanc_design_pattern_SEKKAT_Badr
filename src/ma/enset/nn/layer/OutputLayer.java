package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;
import java.util.List;

public class OutputLayer extends AbstractLayer {
    public OutputLayer(String name, List<Neuron> neurons) { super(name, neurons); }
    public LayerType getType() { return LayerType.OUTPUT; }
}
