package ma.enset.nn.security;

/** PATTERN SINGLETON : contexte de sécurité (utilisateur courant, propre à chaque thread). */
public final class SecurityContext {
    private static final class Holder { static final SecurityContext INSTANCE = new SecurityContext(); }
    public static SecurityContext getInstance() { return Holder.INSTANCE; }

    private final ThreadLocal<User> current = new ThreadLocal<>();
    private SecurityContext() {}
    public void login(User u) { current.set(u); }
    public void logout() { current.remove(); }
    public User currentUser() { return current.get(); }
}
