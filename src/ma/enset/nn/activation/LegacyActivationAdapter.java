package ma.enset.nn.activation;

/**
 * PATTERN ADAPTER (version objet) : fait entrer un LegacyActivation dans la hiérarchie
 * ActivationFunction attendue par les neurones. La dérivée, absente de l'ancienne API,
 * est approchée par différences finies centrées.
 */
public class LegacyActivationAdapter implements ActivationFunction {
    private static final double H = 1e-5;
    private final String name;
    private final LegacyActivation legacy;

    public LegacyActivationAdapter(String name, LegacyActivation legacy) {
        this.name = name;
        this.legacy = legacy;
    }
    public String name() { return name; }
    public double activate(double x) { return legacy.compute(x); }
    public double derivative(double x) { return (legacy.compute(x + H) - legacy.compute(x - H)) / (2 * H); }
}
