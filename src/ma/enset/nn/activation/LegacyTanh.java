package ma.enset.nn.activation;

/** Ancienne fonction d'activation (tangente hyperbolique) qui implémente l'ancienne interface. */
public class LegacyTanh implements LegacyActivation {
    public double compute(double value) { return Math.tanh(value); }
}
