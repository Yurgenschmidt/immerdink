---------------------------- MODULE MC_PackPieces ----------------------------
(* Model values for PackPieces. One line per model in its cfg.               *)
(* Shapes: one kept label; two, both in R (r = 6: a tail of 2 rows) or with  *)
(* a batch label (r = 3: a tail of 1 row); three with a batch label (r = 4:  *)
(* no tail); a label of extent 1 in front. k = 1, 2, 3 at k alignment 2.     *)
EXTENDS PackPieces
Shapes == {[e |-> <<5>>, nr |-> 1, k |-> 2], [e |-> <<3, 2>>, nr |-> 2, k |-> 3], [e |-> <<3, 2>>, nr |-> 1, k |-> 3],
           [e |-> <<2, 2, 2>>, nr |-> 2, k |-> 1], [e |-> <<1, 3, 2>>, nr |-> 3, k |-> 2]}
\* the shapes reach what the claims are about: a tail and none, K padding and none, b = 1 and b > 1
ASSUME \E s \in Shapes : TailLen(s) > 0 /\ NRows(s) > R(s)
ASSUME \E s \in Shapes : TailLen(s) = 0
ASSUME \E s \in Shapes : KHat(s) > s.k
ASSUME \E s \in Shapes : KHat(s) = s.k
KExt == {<<2, 2>>, <<2, 3>>, <<1, 2>>, <<2, 2, 2>>, <<2, 1, 3>>}
KStr == -3..6
NoLay == [shapes |-> {}, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "none"]
NoOrd == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 1, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 1, ws |-> 1, drop |-> {}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
NoKeys == [ext |-> {}, str |-> {}, rule |-> TRUE]
LayPos == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "none"]
LayOwnPlane == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "own_plane"]
LayOwnAlign == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "own_align"]
LayOwnOrder == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "own_order"]
LayPadRows == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "pad_rows"]
LayCutK == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "cut_k"]
LayAnyRows == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "any_rows"]
LayNoBegin == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "no_begin"]
LayNoTail == [shapes |-> Shapes, kal |-> 2, nal |-> 4, N |-> 2, mut |-> "no_tail"]
OrdOne == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 1, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 1, ws |-> 1, drop |-> {}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdCopy == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 2, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 1, ws |-> 1, drop |-> {}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdDouble == [rows |-> <<1, 2, 3>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 2, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 2, ws |-> 1, drop |-> {}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdStreams == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 2, begin |-> 6, piece |-> <<3, 4, 5>>], bufs |-> 2, ws |-> 2, drop |-> {}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdSkip == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 2, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 1, ws |-> 1, drop |-> {}, skip |-> {<<2, 2>>}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdRepeat == [rows |-> <<1, 2, 1>>, fills |-> 1, strm |-> [main |-> 1, copy |-> 2, begin |-> 6, piece |-> <<3, 4, 5>>], bufs |-> 3, ws |-> 3, drop |-> {}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdEarly == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 1, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 1, ws |-> 1, drop |-> {}, skip |-> {}, begin |-> TRUE, early |-> TRUE, nocon |-> {}]
OrdNoBeginSkip == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 1, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 1, ws |-> 1, drop |-> {}, skip |-> {<<2, 2>>}, begin |-> FALSE, early |-> FALSE, nocon |-> {}]
OrdDropCopyPiece == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 2, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 1, ws |-> 1, drop |-> {"copy>piece"}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdDropPieceCopy == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 2, begin |-> 1, piece |-> <<1, 1, 1>>], bufs |-> 1, ws |-> 1, drop |-> {"piece>copy"}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdDropWs == [rows |-> <<1, 2>>, fills |-> 1, strm |-> [main |-> 1, copy |-> 2, begin |-> 6, piece |-> <<3, 4, 5>>], bufs |-> 2, ws |-> 1, drop |-> {"ws"}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdDropSameRow == [rows |-> <<1, 2, 1>>, fills |-> 1, strm |-> [main |-> 1, copy |-> 2, begin |-> 6, piece |-> <<3, 4, 5>>], bufs |-> 3, ws |-> 3, drop |-> {"same_row"}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdDropPieceCon == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 2, begin |-> 6, piece |-> <<3, 4, 5>>], bufs |-> 2, ws |-> 2, drop |-> {"piece>con"}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdDropConBegin == [rows |-> <<1, 2>>, fills |-> 2, strm |-> [main |-> 1, copy |-> 2, begin |-> 6, piece |-> <<3, 4, 5>>], bufs |-> 2, ws |-> 2, drop |-> {"con>begin"}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
OrdDropBeginPiece == [rows |-> <<1, 2>>, fills |-> 1, strm |-> [main |-> 1, copy |-> 2, begin |-> 6, piece |-> <<3, 4, 5>>], bufs |-> 2, ws |-> 2, drop |-> {"begin>piece"}, skip |-> {}, begin |-> TRUE, early |-> FALSE, nocon |-> {}]
\* every piece of the second fill forgotten; the first fill abandoned, then a piece forgotten
OrdSkipAll == [OrdStreams EXCEPT !.skip = {<<2, 1>>, <<2, 2>>}]
OrdAbandon == [OrdStreams EXCEPT !.skip = {<<2, 2>>}, !.nocon = {1}]
OrdDropBeginCon == [OrdSkipAll EXCEPT !.drop = {"begin>con"}]
OrdDropPieceBegin == [OrdAbandon EXCEPT !.drop = {"piece>begin"}]
KeyRule == [ext |-> KExt, str |-> KStr, rule |-> TRUE]
KeyNoRule == [ext |-> KExt, str |-> KStr, rule |-> FALSE]
=============================================================================
