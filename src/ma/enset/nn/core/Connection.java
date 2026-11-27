package ma.enset.nn.core;

/** Connexion pondérée : poids W (réel entre 0 et 1 à la création), neurone source, neurone destination. */
public class Connection {
    private final Neuron source;
    private final Neuron destination;
    private double weight;

    public Connection(Neuron source, Neuron destination, double weight) {
        if (weight < 0.0 || weight > 1.0)
            throw new IllegalArgumentException("Le poids initial doit appartenir à [0,1] : " + weight);
        this.source = source; this.destination = destination; this.weight = weight;
    }
    public Neuron getSource() { return source; }
    public Neuron getDestination() { return destination; }
    public double getWeight() { return weight; }

    /** Mise à jour par l'apprentissage (le gradient peut sortir le poids de [0,1] : hypothèse documentée). */
    public void adjust(double delta) { this.weight += delta; }
}
