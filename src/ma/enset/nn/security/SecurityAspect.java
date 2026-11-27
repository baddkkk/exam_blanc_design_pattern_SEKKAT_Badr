package ma.enset.nn.security;

import ma.enset.nn.aop.Aspect;
import ma.enset.nn.aop.Invocation;
import ma.enset.nn.logging.AppLogger;

/**
 * ASPECT de sécurité : (1) toute méthode exige un utilisateur authentifié,
 * (2) si la méthode porte @Secured, l'utilisateur doit posséder l'un des rôles listés.
 * Les refus sont tracés dans le journal (audit).
 */
public class SecurityAspect implements Aspect {
    @Override
    public Object around(Invocation inv) throws Throwable {
        User u = SecurityContext.getInstance().currentUser();
        if (u == null) deny("accès refusé à " + inv.signature() + " : utilisateur non authentifié");
        Secured s = inv.getMethod().getAnnotation(Secured.class);
        if (s != null && !u.hasAnyRole(s.roles()))
            deny("accès refusé à " + inv.signature() + " pour " + u + " (rôles requis : " + String.join("|", s.roles()) + ")");
        return inv.proceed();
    }
    private void deny(String msg) {
        AppLogger.getInstance().warn("SECURITE " + msg);
        throw new AccessDeniedException(msg);
    }
}
