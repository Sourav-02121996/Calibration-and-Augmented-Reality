CXX = clang++
CXXFLAGS = -std=c++17 -O2 -Wall -Iinclude $(shell pkg-config --cflags opencv4)
LDFLAGS = $(shell pkg-config --libs opencv4)

SRCDIR = src
OBJDIR = build

# Calibration program (Tasks 1-3)
CALIB_SRCS = $(SRCDIR)/calibration.cpp $(SRCDIR)/calibration_utils.cpp
CALIB_OBJS = $(patsubst $(SRCDIR)/%.cpp,$(OBJDIR)/%.o,$(CALIB_SRCS))
CALIB_TARGET = calibrate

# AR overlay program (Tasks 4-6)
AR_SRCS = $(SRCDIR)/ar_overlay.cpp $(SRCDIR)/calibration_utils.cpp $(SRCDIR)/virtual_object.cpp
AR_OBJS = $(patsubst $(SRCDIR)/%.cpp,$(OBJDIR)/%.o,$(AR_SRCS))
AR_TARGET = ar_overlay

# Harris corner detection (Task 7)
HARRIS_SRCS = $(SRCDIR)/harris.cpp
HARRIS_OBJS = $(patsubst $(SRCDIR)/%.cpp,$(OBJDIR)/%.o,$(HARRIS_SRCS))
HARRIS_TARGET = harris

# ORB feature-based AR (Uber extension 2)
FEATURE_AR_SRCS = $(SRCDIR)/feature_ar.cpp $(SRCDIR)/calibration_utils.cpp $(SRCDIR)/virtual_object.cpp
FEATURE_AR_OBJS = $(patsubst $(SRCDIR)/%.cpp,$(OBJDIR)/%.o,$(FEATURE_AR_SRCS))
FEATURE_AR_TARGET = feature_ar

all: dirs $(CALIB_TARGET) $(AR_TARGET) $(HARRIS_TARGET) $(FEATURE_AR_TARGET)

dirs:
	@mkdir -p $(OBJDIR) assets data

$(CALIB_TARGET): $(CALIB_OBJS) | dirs
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(AR_TARGET): $(AR_OBJS) | dirs
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(HARRIS_TARGET): $(HARRIS_OBJS) | dirs
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(FEATURE_AR_TARGET): $(FEATURE_AR_OBJS) | dirs
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(OBJDIR)/%.o: $(SRCDIR)/%.cpp | dirs
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(OBJDIR) $(CALIB_TARGET) $(AR_TARGET) $(HARRIS_TARGET) $(FEATURE_AR_TARGET)

.PHONY: all clean dirs
