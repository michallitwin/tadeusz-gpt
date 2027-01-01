from tadeusz.classify import TfidfConfig, build_classifier, score, strongest_words


def test_score_counts_every_poet_the_same():
    true = ["Mickiewicz"] * 4 + ["Słowacki"]
    scores = score(true, ["Mickiewicz"] * 5)
    assert scores["accuracy"] == 0.8
    assert scores["f1"]["Słowacki"] == 0
    assert scores["macro_f1"] < 0.2  # accuracy hides that the rare poet is never found
    assert scores["confusion"][1][0] == 1


def test_the_classifier_learns_a_simple_difference():
    texts = ["las i góra", "las i rzeka", "las i pole", "kot w domu", "kot w worku", "kot w bucie"]
    poets = ["Mickiewicz"] * 3 + ["Konopnicka"] * 3
    classifier = build_classifier(TfidfConfig("word", (1, 1), 1.0)).fit(
        texts + ["ten las", "ten kot", "a miś"], poets + ["Mickiewicz", "Konopnicka", "Tetmajer"]
    )
    assert list(classifier.predict(["las i łąka", "kot w lesie"])) == ["Mickiewicz", "Konopnicka"]
    assert "kot" in strongest_words(classifier, 2)["Konopnicka"]
