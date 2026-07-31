classifier(X,C) :: event(X,C).
seen_classifier(Seen,K) :: seen_context(Seen,K).

context_value(K) :- between(0,3,K).
detect(Seen,X,0) :- event(X,0).
detect(Seen,X,S) :- event(X,1), context_value(K), seen_context(Seen,K), is(S, +(K,1)).
?- detect(seen,input,S).