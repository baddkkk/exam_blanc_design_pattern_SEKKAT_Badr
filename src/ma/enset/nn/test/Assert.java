package ma.enset.nn.test;

import java.util.Objects;

public final class Assert {
    private Assert() {}
    public static void assertTrue(boolean c, String msg) { if (!c) throw new AssertionError(msg); }
    public static void assertEquals(Object exp, Object act, String msg) {
        if (!Objects.equals(exp, act)) throw new AssertionError(msg + " : attendu <" + exp + "> mais obtenu <" + act + ">");
    }
    public static void assertEquals(double exp, double act, double eps, String msg) {
        if (Math.abs(exp - act) > eps) throw new AssertionError(msg + " : attendu <" + exp + "> mais obtenu <" + act + ">");
    }
    public static <T extends Throwable> T assertThrows(Class<T> type, Runnable r, String msg) {
        try { r.run(); }
        catch (Throwable t) {
            if (type.isInstance(t)) return type.cast(t);
            throw new AssertionError(msg + " : exception attendue " + type.getSimpleName() + " mais obtenu " + t);
        }
        throw new AssertionError(msg + " : exception " + type.getSimpleName() + " attendue, aucune levée");
    }
}
