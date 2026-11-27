package ma.enset.nn.aop;

/** Un aspect = un conseil "around" appliqué à tous les appels des objets proxifiés. */
public interface Aspect {
    Object around(Invocation invocation) throws Throwable;
}
