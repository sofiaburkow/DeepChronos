# Neural predicates for the temporal logic
classifier(X,C) :: event(X,C).
context_classifier(Context,K) :: context_id(Context,K).

context_value(K) :- between(0,3,K).
detect(X,Context,0) :- event(X,0).
detect(X,Context,S) :- event(X,1), context_value(K), context_id(Context,K), is(S, +(K,1)).
?- detect(input,context,S).