package ma.enset.nn.core;

import ma.enset.nn.activation.ActivationFunction;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Neurone : biais b, fonction d'activation (Strategy) et connexions entrantes/sortantes. */
public class Neuron {
    private final String id;
    private final int index;                 // position dans sa couche
    private double bias;
    private ActivationFunction activation;
    private final List<Connection> incoming = new ArrayList<>();
    private final List<Connection> outgoing = new ArrayList<>();

    public Neuron(String id, int index, double bias, ActivationFunction activation) {
        this.id = id; this.index = index; this.bias = bias; this.activation = activation;
    }

    /** S = somme_i (X_i * W_i) + b, avec X_i la sortie du i-ème neurone de la couche précédente. */
    public double weightedSum(double[] previousOutputs) {
        double s = bias;
        for (Connection c : incoming) s += previousOutputs[c.getSource().getIndex()] * c.getWeight();
        return s;
    }
    public double activate(double sum) { return activation.activate(sum); }

    public void addIncoming(Connection c) { incoming.add(c); }
    public void addOutgoing(Connection c) { outgoing.add(c); }
    public List<Connection> getIncoming() { return Collections.unmodifiableList(incoming); }
    public List<Connection> getOutgoing() { return Collections.unmodifiableList(outgoing); }

    public String getId() { return id; }
    public int getIndex() { return index; }
    public double getBias() { return bias; }
    public void setBias(double bias) { this.bias = bias; }
    public ActivationFunction getActivation() { return activation; }
    public void setActivation(ActivationFunction a) { this.activation = a; }   // interchangeable à l'exécution
}
