from streamlit.testing.v1 import AppTest
from streamlit.util import calc_md5

BUTTONS = [
    "Run image manipulation", "Run edge detection", "Run contrast adjustment",
    "Run feature comparison", "Run eigenface experiment", "Run YOLO11", "Run segmentation",
]


def page(index):
    test = AppTest.from_file("app.py", default_timeout=300)
    test.run()
    if index:
        # AppTest.switch_page only resolves legacy pages backed by separate scripts.
        test._page_hash = calc_md5(f"lab-{index}")
        test.run()
    assert not test.exception, test.exception
    return test


if __name__ == "__main__":
    import sys

    targets = list(map(int, sys.argv[1:])) or list(range(8))
    for index in targets:
        app = page(index)
        if index:
            button = next(button for button in app.button if button.label == BUTTONS[index - 1])
            button.click().run()
        assert not app.exception, app.exception
        print(f"Page {index} rendered; errors: {[element.value for element in app.error]}", flush=True)
    if 2 in targets:
        app = page(2)
        app.number_input[0].set_value(300)
        app.button[0].click().run()
        assert app.error and "low < high" in app.error[0].value
        print("Lab 2 invalid thresholds correctly rejected.")
    if 6 in targets:
        app = page(6)
        app.radio[0].set_value("Example video").run()
        app.number_input[0].set_value(3)
        app.button[0].click().run()
        assert not app.error and not app.exception and app.get("imgs"), (app.error, app.exception)
        print("Lab 6 sample video through the page.")
        app = page(6)
        checkpoints = app.selectbox[0].options[1:]
        if checkpoints:
            app.selectbox[0].set_value(checkpoints[0]).run()
            app.button[0].click().run()
            assert not app.error and not app.exception and app.get("imgs"), (app.error, app.exception)
            print("Lab 6 custom checkpoint on held-out image through the page.")
    if 7 in targets:
        app = page(7)
        app.selectbox[0].set_value("Natural scene (Ultralytics bus)").run()
        app.radio[0].set_value("Semantic DeepLabV3").run()
        app.button[0].click().run()
        assert not app.error and not app.exception and len(app.get("imgs")) >= 3, (app.error, app.exception)
        print("Lab 7 DeepLabV3 through the page.")
