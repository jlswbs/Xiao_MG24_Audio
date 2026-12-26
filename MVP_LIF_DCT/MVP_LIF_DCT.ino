// MVP base LiF network and DCT //

#include "em_cmu.h"
#include "em_gpio.h"
#include "dmadrv.h"
#include "em_prs.h"
#include "em_timer.h"
#include "em_vdac.h"
#include "sl_math_mvp.h"
#include "sl_se_manager.h"
#include "sl_se_manager_entropy.h"

#define SAMPLE_RATE     44100
#define BLOCK_SIZE      128
#define PRS_CH_TIMER    0
#define N_NEURONS       128

#define SPATIAL_SIGMA   3.0f
#define THRESHOLD       0.25f
#define V_RESET         -0.05f
#define ALPHA           0.87f
#define REFRAC          10
#define BIAS            0.035f

alignas(4) float16_t idctMatrixData[BLOCK_SIZE * BLOCK_SIZE];
alignas(4) float16_t spectrumData[BLOCK_SIZE];
alignas(4) float16_t targetSpectrum[BLOCK_SIZE];
alignas(4) float16_t tempVec[BLOCK_SIZE];
alignas(4) float16_t audioOutData[BLOCK_SIZE];
alignas(4) float16_t dacOffsetVector[BLOCK_SIZE];
alignas(4) float16_t eqCurveLIF[BLOCK_SIZE];

alignas(4) float16_t W_lif_data[N_NEURONS * N_NEURONS];
alignas(4) float16_t V[N_NEURONS];
alignas(4) float16_t spike[N_NEURONS];
alignas(4) float16_t spikeSign[N_NEURONS];
alignas(4) float16_t z_data[N_NEURONS];
alignas(4) float16_t biasVec[N_NEURONS];
alignas(4) uint8_t   refrac[N_NEURONS];

sl_math_matrix_f16_t matIDCT;
sl_math_matrix_f16_t matSpike, matW, matZ;

uint16_t dacBufL[2][BLOCK_SIZE];
uint16_t dacBufR[2][BLOCK_SIZE];

LDMA_Descriptor_t descL[2];
LDMA_Descriptor_t descR[2];

unsigned int dmaChL = 0;
unsigned int dmaChR = 0;

volatile uint8_t readyBufIdx = 0;
volatile bool needNextBlock = false;
uint32_t blockCounter = 0;

static uint32_t rngState = 0x12345678u;

static void init_hardware_entropy(void) {

  sl_se_command_context_t cmd_ctx;
  uint32_t trng_seed = 0;
  sl_se_init();
  sl_se_init_command_context(&cmd_ctx);
  if (sl_se_get_random(&cmd_ctx, &trng_seed, sizeof(trng_seed)) == SL_STATUS_OK && trng_seed != 0) {
    rngState = trng_seed;
  } else {
    rngState ^= DWT->CYCCNT;
  }

}

static inline uint32_t xorshift32(void) {

  uint32_t x = rngState;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rngState = x;
  return x;

}

static inline float frand(void) {

  return ((float)(xorshift32() & 0xFFFF) / 32768.0f) - 1.0f;

}

static inline float grand(void) {
  return (frand() + frand() + frand() + frand()) * 0.5f;
}

bool dmaCallbackL(unsigned int channel, unsigned int sequenceNo, void *userParam) {

  (void)channel; (void)userParam;
  readyBufIdx = (sequenceNo & 1) ? 0 : 1;
  needNextBlock = true;
  return true;

}

static void scale_spectral_radius_lif(float targetRadius) {

  static float v[N_NEURONS];
  static float Wf[N_NEURONS * N_NEURONS];

  for (int r = 0; r < N_NEURONS; r++) {
    for (int c = 0; c < N_NEURONS; c++) {
      Wf[r * N_NEURONS + c] = (float)W_lif_data[r * N_NEURONS + c];
    }
    v[r] = grand();
  }

  float lambda = 0.0f;
  for (int iter = 0; iter < 40; iter++) {
    float w[N_NEURONS];
    float norm = 0.0f;
    for (int i = 0; i < N_NEURONS; i++) {
      float s = 0.0f;
      for (int j = 0; j < N_NEURONS; j++) s += Wf[i * N_NEURONS + j] * v[j];
      w[i] = s;
      norm += s * s;
    }
    norm = sqrtf(norm);
    if (norm < 1e-6f) { lambda = 0.0f; break; }
    lambda = norm;
    for (int i = 0; i < N_NEURONS; i++) v[i] = w[i] / norm;
  }

  if (lambda > 1e-6f) {
    float scale = targetRadius / lambda;
    for (int i = 0; i < N_NEURONS * N_NEURONS; i++) {
      W_lif_data[i] = (float16_t)((float)W_lif_data[i] * scale);
    }
  }

}

void setupMVP_LIF(void) {

  for (int r = 0; r < N_NEURONS; r++) {
    for (int c = 0; c < N_NEURONS; c++) {
      int dist = abs(r - c);
      if (dist > N_NEURONS / 2) dist = N_NEURONS - dist;
      float spatial = expf(-(float)(dist * dist) / (SPATIAL_SIGMA * SPATIAL_SIGMA));
      float w = spatial * grand() * 1.4f;
      if (r == c) w = grand() * 0.04f;
      W_lif_data[r * N_NEURONS + c] = (float16_t)w;
    }
  }

  scale_spectral_radius_lif(1.25f);

  sl_math_matrix_init_f16(&matW,     N_NEURONS, N_NEURONS, W_lif_data);
  sl_math_matrix_init_f16(&matZ,     N_NEURONS, 1, z_data);
  sl_math_matrix_init_f16(&matSpike, N_NEURONS, 1, spike);

  for (int i = 0; i < N_NEURONS; i++) {
    float b = BIAS * (0.5f + (frand() * 0.5f + 0.5f));
    biasVec[i] = (float16_t)b;
  }

  for (int i = 0; i < N_NEURONS; i++) {
    V[i]         = (float16_t)(grand() * 0.35f + 0.15f);
    spike[i]     = (float16_t)0.0f;
    refrac[i]    = 0;
    spikeSign[i] = (float16_t)((xorshift32() & 1) ? 1.0f : -1.0f);
  }

  eqCurveLIF[0] = (float16_t)0.0f;
  for (int k = 1; k < BLOCK_SIZE; k++) {
    float val = 3.5f / sqrtf((float)k + 4.0f);
    eqCurveLIF[k] = (float16_t)val;
  }

}

static inline void lif_step(void) {

  sl_math_mvp_matrix_mult_f16(&matW, &matSpike, &matZ);

  sl_math_mvp_vector_scale_f16(V, (float16_t)ALPHA, V, N_NEURONS);
  sl_math_mvp_vector_add_f16(V, z_data, V, N_NEURONS);

  sl_math_mvp_vector_add_f16(V, biasVec, V, N_NEURONS);

  for (int i = 0; i < N_NEURONS; i++) {
    if (refrac[i] > 0) {
      refrac[i]--;
      spike[i] = (float16_t)0.0f;
      V[i]     = (float16_t)V_RESET;
    } else if ((float)V[i] > THRESHOLD) {
      spike[i] = spikeSign[i];
      refrac[i] = REFRAC;
      V[i]     = (float16_t)V_RESET;
    } else {
      spike[i] = (float16_t)0.0f;
    }
  }

}

void setupMVP_IDCT(void) {

  float norm0 = sqrtf(1.0f / (float)BLOCK_SIZE);
  float normK = sqrtf(2.0f / (float)BLOCK_SIZE);

  for (int n = 0; n < BLOCK_SIZE; n++) {
    for (int k = 0; k < BLOCK_SIZE; k++) {
      float scale = (k == 0) ? norm0 : normK;
      float val = scale * cosf((M_PI / (float)BLOCK_SIZE) * ((float)n + 0.5f) * (float)k);
      idctMatrixData[n * BLOCK_SIZE + k] = (float16_t)val;
    }
  }
  sl_math_matrix_init_f16(&matIDCT, BLOCK_SIZE, BLOCK_SIZE, idctMatrixData);

  sl_math_mvp_vector_fill_f16(spectrumData, (float16_t)0.0f, BLOCK_SIZE);
  sl_math_mvp_vector_fill_f16(targetSpectrum, (float16_t)0.0f, BLOCK_SIZE);
  sl_math_mvp_vector_fill_f16(dacOffsetVector, (float16_t)2047.0f, BLOCK_SIZE);

}

void renderBlockMVP(uint8_t bufIdx) {

  blockCounter++;

  if ((blockCounter & 4) == 0) {
    lif_step();
    sl_math_mvp_vector_mult_f16(spike, eqCurveLIF, targetSpectrum, BLOCK_SIZE);
  }

  sl_math_mvp_vector_scale_f16(spectrumData, (float16_t)0.88f, spectrumData, BLOCK_SIZE);
  sl_math_mvp_vector_scale_f16(targetSpectrum, (float16_t)0.12f, tempVec, BLOCK_SIZE);
  sl_math_mvp_vector_add_f16(spectrumData, tempVec, spectrumData, BLOCK_SIZE);

  sl_math_mvp_matrix_vector_mult_f16(&matIDCT, spectrumData, audioOutData);

  sl_math_mvp_vector_clip_f16(audioOutData, audioOutData, (float16_t)-1.0f, (float16_t)1.0f, BLOCK_SIZE);
  sl_math_mvp_vector_scale_f16(audioOutData, (float16_t)2046.0f, audioOutData, BLOCK_SIZE);
  sl_math_mvp_vector_add_f16(audioOutData, dacOffsetVector, audioOutData, BLOCK_SIZE);

  for (int i = 0; i < BLOCK_SIZE; i++) {
    uint16_t dacVal = (uint16_t)audioOutData[i];
    dacBufL[bufIdx][i] = dacVal;
    dacBufR[bufIdx][i] = 4095 - dacVal;
  }

}

void setupVDAC_PRS_Mode(void) {

  CMU_ClockEnable(cmuClock_VDAC0, true);
  CMU_ClockEnable(cmuClock_GPIO, true);
  CMU_ClockEnable(cmuClock_PRS, true);

  GPIO_PinModeSet(gpioPortC, 0, gpioModeDisabled, 0);
  GPIO_PinModeSet(gpioPortC, 2, gpioModeDisabled, 0);
  GPIO->CDBUSALLOC |= GPIO_CDBUSALLOC_CDEVEN0_VDAC0CH0;
  GPIO->CDBUSALLOC |= GPIO_CDBUSALLOC_CDEVEN1_VDAC0CH1;

  PRS_SourceAsyncSignalSet(PRS_CH_TIMER, PRS_ASYNC_CH_CTRL_SOURCESEL_TIMER2, PRS_TIMER2_OF);
  PRS_ConnectConsumer(PRS_CH_TIMER, prsTypeAsync, prsConsumerVDAC0_ASYNCTRIGCH0);
  PRS_ConnectConsumer(PRS_CH_TIMER, prsTypeAsync, prsConsumerVDAC0_ASYNCTRIGCH1);

  VDAC_Init_TypeDef vdacInit = VDAC_INIT_DEFAULT;
  vdacInit.prescaler = VDAC_PrescaleCalc(VDAC0, 1000000);
  vdacInit.reference = vdacRef2V5;
  VDAC_Init(VDAC0, &vdacInit);

  VDAC_InitChannel_TypeDef ch = VDAC_INITCHANNEL_DEFAULT;
  ch.enable = true;
  ch.mainOutEnable = false;
  ch.auxOutEnable = true;
  ch.trigMode = vdacTrigModeAsyncPrs;

  ch.port = vdacChPortC; ch.pin = 0;
  VDAC_InitChannel(VDAC0, &ch, 0);
  ch.port = vdacChPortC; ch.pin = 2;
  VDAC_InitChannel(VDAC0, &ch, 1);

  VDAC_Enable(VDAC0, 0, true);
  VDAC_Enable(VDAC0, 1, true);

}

void setupDMA_PingPong(void) {

  DMADRV_Init();
  DMADRV_AllocateChannel(&dmaChL, NULL);
  DMADRV_AllocateChannel(&dmaChR, NULL);

  LDMA_TransferCfg_t periL = LDMA_TRANSFER_CFG_PERIPHERAL(ldmaPeripheralSignal_VDAC0CH0REQ);
  LDMA_TransferCfg_t periR = LDMA_TRANSFER_CFG_PERIPHERAL(ldmaPeripheralSignal_VDAC0CH1REQ);

  descL[0] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(&dacBufL[0][0], &VDAC0->CH0F, BLOCK_SIZE, 1);
  descL[0].xfer.size = ldmaCtrlSizeHalf;
  descL[0].xfer.doneIfs = 1;

  descL[1] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(&dacBufL[1][0], &VDAC0->CH0F, BLOCK_SIZE, -1);
  descL[1].xfer.size = ldmaCtrlSizeHalf;
  descL[1].xfer.doneIfs = 1;

  descR[0] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(&dacBufR[0][0], &VDAC0->CH1F, BLOCK_SIZE, 1);
  descR[0].xfer.size = ldmaCtrlSizeHalf;
  descR[0].xfer.doneIfs = 0;

  descR[1] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(&dacBufR[1][0], &VDAC0->CH1F, BLOCK_SIZE, -1);
  descR[1].xfer.size = ldmaCtrlSizeHalf;
  descR[1].xfer.doneIfs = 0;

  DMADRV_LdmaStartTransfer(dmaChL, &periL, &descL[0], dmaCallbackL, NULL);
  DMADRV_LdmaStartTransfer(dmaChR, &periR, &descR[0], NULL, NULL);

}

void setupTimer_PRS(void) {

  CMU_ClockEnable(cmuClock_TIMER2, true);
  TIMER_Init_TypeDef timerInit = TIMER_INIT_DEFAULT;
  timerInit.enable = false;
  TIMER_Init(TIMER2, &timerInit);

  uint32_t topValue = (CMU_ClockFreqGet(cmuClock_TIMER2) / SAMPLE_RATE) - 1;
  TIMER_TopSet(TIMER2, topValue);
  TIMER_Enable(TIMER2, true);

}

void setup(void) {

  sli_mvp_init();
  init_hardware_entropy();

  setupMVP_LIF();
  setupMVP_IDCT();

  renderBlockMVP(0);
  renderBlockMVP(1);

  setupVDAC_PRS_Mode();
  setupDMA_PingPong();
  setupTimer_PRS();

}

void loop(void) {

  if (needNextBlock) {
    needNextBlock = false;
    renderBlockMVP(readyBufIdx);
  }

}