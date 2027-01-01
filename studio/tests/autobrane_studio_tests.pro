QT += core gui qml quick quickcontrols2 network dbus svg testlib
CONFIG += c++20 testcase
TARGET = autobrane_studio_tests
TEMPLATE = app

INCLUDEPATH += ../src

HEADERS += \
    ../src/selfie_comparison.h \
    ../src/flight_canvas.h \
    ../src/brane_atlas.h \
    ../src/brane_palette.h \
    ../src/autobrane_tile.h \
    ../src/concept_brane.h \
    ../src/mapper_reeb.h \
    ../src/thick_brane.h \
    ../src/attractor_poincare.h \
    ../src/strand_tile.h \
    ../src/autobrane_flight.h \
    ../src/emotion_starchart.h \
    ../src/engine_client.h \
    ../src/filepicker.h \
    ../src/jacobian_lens_canvas.h \
    ../src/lens_widget.h \
    ../src/link_canvas.h \
    ../src/logit_lens_canvas.h \
    ../src/perplexity_histogram.h \
    ../src/portalfilepicker.h \
    ../src/space_viewer.h \
    ../src/svg_icon_provider.h \
    ../src/tap_scope.h \
    ../src/theme.h \
    ../src/translator.h \
    ../src/xenobrane_studio.h

SOURCES += \
    autobrane_studio_tests.cpp \
    ../src/selfie_comparison.cpp \
    ../src/flight_canvas.cpp \
    ../src/brane_atlas.cpp \
    ../src/autobrane_tile.cpp \
    ../src/concept_brane.cpp \
    ../src/mapper_reeb.cpp \
    ../src/thick_brane.cpp \
    ../src/attractor_poincare.cpp \
    ../src/strand_tile.cpp \
    ../src/autobrane_flight.cpp \
    ../src/emotion_starchart.cpp \
    ../src/engine_client.cpp \
    ../src/jacobian_lens_canvas.cpp \
    ../src/lens_widget.cpp \
    ../src/link_canvas.cpp \
    ../src/logit_lens_canvas.cpp \
    ../src/perplexity_histogram.cpp \
    ../src/portalfilepicker.cpp \
    ../src/space_viewer.cpp \
    ../src/svg_icon_provider.cpp \
    ../src/tap_scope.cpp \
    ../src/theme.cpp \
    ../src/translator.cpp \
    ../src/xenobrane_studio.cpp

RESOURCES += ../src/resources.qrc
