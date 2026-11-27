package ma.enset.nn.activation;

/** Sigmoïde : f(x) = 1 / (1 + e^-x). */
public class SigmoidActivation implements ActivationFunction {
    public String name() { return "sigmoid"; }
    public double activate(double x) { return 1.0 / (1.0 + Math.exp(-x)); }
    public double derivative(double x) { double s = activate(x); return s * (1 - s); }
}
