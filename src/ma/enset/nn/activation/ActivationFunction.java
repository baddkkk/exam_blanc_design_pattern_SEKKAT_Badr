package ma.enset.nn.activation;

/**
 * PATTERN STRATEGY - interface commune de la famille des fonctions d'activation.
 * Chaque neurone détient une référence vers une ActivationFunction interchangeable.
 */
public interface ActivationFunction {
    String name();

    /** f(x) pour une valeur scalaire (somme pondérée S d'un neurone). */
    double activate(double x);

    /** f'(x) : dérivée par rapport à la somme pondérée (utilisée par l'apprentissage). */
    double derivative(double x);

    /** Vrai pour les fonctions qui agissent sur toute la couche (ex. SoftMax). */
    default boolean isVectorial() { return false; }

    /** Applique la fonction à tout un vecteur de sommes pondérées. */
    default double[] activateAll(double[] z) {
        double[] r = new double[z.length];
        for (int i = 0; i < z.length; i++) r[i] = activate(z[i]);
        return r;
    }
}
